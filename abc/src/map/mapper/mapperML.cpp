#include <torch/script.h>
#include <torch/torch.h>

extern "C" {
#include "map/mapper/mapperInt.h"
#include "map/mapper/mapperML.h"
}

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

ABC_NAMESPACE_IMPL_START
extern "C" {
    int  Map_CanonComputeFast( Map_Man_t * p, int nVarsMax, int nVarsReal, unsigned uTruth[], unsigned char * puPhases, unsigned uTruthRes[] );
    void Map_TruthsCutOne( Map_Man_t * p, Map_Cut_t * pCut, unsigned uTruth[] );
}

extern "C" {
    Map_MlContext_t * Map_MlContextCreate( const char * );
    void Map_MlContextFree( Map_MlContext_t * );
    void Map_MlParamsDefault( Map_MlParams_t * );
    int  Map_MlFilterCuts( Map_Man_t *, Map_MlContext_t *, const Map_MlParams_t * );
}

static constexpr int ML_FEAT_PER_NODE = 3;
static constexpr int ML_MAX_LEAVES    = 5;
static constexpr int ML_FEAT_DIM      = (1 + ML_MAX_LEAVES) * ML_FEAT_PER_NODE;
static constexpr int ML_BATCH_SIZE    = 2048;

struct Map_MlContext_t_
{
    torch::jit::script::Module encoder;
    torch::jit::script::Module classifier;
    torch::jit::script::Module predictor;
    bool valid = false;
};

struct CutRec
{
    Map_Node_t * pNode;
    Map_Cut_t  * pCut;
    int32_t      tt_pos;
    int32_t      tt_neg;
    float        feat[ML_FEAT_DIM];
    float        score;
    float        delay;
    float        estArr;
    bool         keep;
};

static inline void ComputeNodeFeat( Map_Node_t * pReg, int maxLevel, int maxFanout, int maxCuts, float * out ){
    out[0] = (maxLevel  > 0) ? (float)pReg->Level / (float)maxLevel   : 0.0f;
    out[1] = (maxFanout > 0) ? (float)pReg->nRefs / (float)maxFanout  : 0.0f;

    int cnt = 0;
    if ( pReg->pCuts )
        for ( Map_Cut_t * cc = pReg->pCuts->pNext; cc; cc = cc->pNext )
            ++cnt;

    out[2] = (maxCuts > 0) ? (float)cnt / (float)maxCuts : 0.0f;
}

static bool ExtractFeat( Map_Node_t * pNode, Map_Cut_t * pCut, int maxLevel, int maxFanout, int maxCuts, float feat[ML_FEAT_DIM] ){
    std::memset( feat, 0, sizeof(float) * ML_FEAT_DIM );

    Map_Node_t * pRoot = Map_Regular( pNode );
    if ( !pRoot || !pCut )
        return false;

    ComputeNodeFeat( pRoot, maxLevel, maxFanout, maxCuts, feat );

    int nLeaves = pCut->nLeaves;
    if ( nLeaves > ML_MAX_LEAVES )
        nLeaves = ML_MAX_LEAVES;
    
    for ( int i = 0; i < nLeaves; ++i )
    {
        Map_Node_t * pLeaf = Map_Regular( pCut->ppLeaves[i] );
        if ( pLeaf )
            ComputeNodeFeat( pLeaf, maxLevel, maxFanout, maxCuts, feat + (i + 1) * ML_FEAT_PER_NODE );
    }
    return true;
}

static at::Tensor ToTensor1I64( const std::vector<int64_t> & v )
{
    auto t = torch::from_blob( (void *)v.data(), { (long)v.size() }, torch::TensorOptions().dtype(torch::kInt64) ).clone();
    return t;
}

static at::Tensor ToTensor2F32( const std::vector<float> & v, int rows, int cols )
{
    auto t = torch::from_blob( (void *)v.data(), { rows, cols }, torch::TensorOptions().dtype(torch::kFloat32) ).clone();
    return t;
}

static torch::Tensor ExtractTensor( const torch::jit::IValue & v )
{
    if ( v.isTensor() )
        return v.toTensor();
    if ( v.isTuple() )
    {
        const auto & els = v.toTuple()->elements();
        if ( !els.empty() && els[0].isTensor() )
            return els[0].toTensor();
    }
    throw std::runtime_error( "Unexpected TorchScript output type." );
}

static void CollectRecords( Map_Man_t * pMan, int maxLevel, int maxFanout, int maxCuts, std::vector<CutRec> & recs, std::vector<int> & nodeStart ){
    recs.clear();
    nodeStart.assign( pMan->vMapObjs->nSize + 1, 0 );

    for ( int i = 0; i < pMan->vMapObjs->nSize; ++i )
    {
        nodeStart[i] = (int)recs.size();

        Map_Node_t * pNode = (Map_Node_t *)pMan->vMapObjs->pArray[i];
        if ( !pNode || !Map_NodeIsAnd(pNode) || !pNode->pCuts )
            continue;

        for ( Map_Cut_t * pCut = pNode->pCuts->pNext; pCut; pCut = pCut->pNext )
        {
            CutRec r;
            r.pNode  = pNode;
            r.pCut   = pCut;
            r.tt_pos = 0;
            r.tt_neg = 0;
            r.score  = 0.0f;
            r.delay  = std::numeric_limits<float>::max();
            r.estArr = 0.0f;
            r.keep   = true;

            unsigned uTruthRaw[2]     = { 0, 0 };
            Map_TruthsCutOne( pMan, pCut, uTruthRaw );
            unsigned uTruthCanon[2]   = { 0, 0 };
            unsigned char uPhases[32] = { 0 };

            if ( !Map_CanonComputeFast( pMan, pMan->nVarsMax, pCut->nLeaves,
                                        uTruthRaw, uPhases, uTruthCanon ) )
            {
                uTruthCanon[0] = (unsigned)pCut->uTruth;
            }

            r.tt_pos = (int32_t)uTruthCanon[0];

            // Negative canonical (negated truth table)
            unsigned uTruthNeg[2] = { ~uTruthRaw[0], 0 };
            unsigned uTruthCanonNeg[2] = {0, 0};
            unsigned char uPhasesNeg[32] = {0};
            if (!Map_CanonComputeFast(pMan, pMan->nVarsMax, pCut->nLeaves,
                          uTruthNeg, uPhasesNeg, uTruthCanonNeg))
            {
                uTruthCanonNeg[0] = ~(unsigned)pCut->uTruth;
            }
            r.tt_neg = (int32_t)uTruthCanonNeg[0];

            if ( !ExtractFeat( pNode, pCut, maxLevel, maxFanout, maxCuts, r.feat ) )
                continue;

            recs.push_back( r );
        }
    }

    nodeStart[pMan->vMapObjs->nSize] = (int)recs.size();
}

/* ---------- helper: exact implementability check for one canonical TT ----------*/
static bool IsImplementable(Map_SuperLib_t * pLib, int32_t tt_pos, int32_t tt_neg)
{
    unsigned uTruth[2];

    // positive phase
    uTruth[0] = (unsigned)tt_pos;
    uTruth[1] = uTruth[0];
    if (Map_SuperTableLookupC(pLib, uTruth))
        return true;

    // negative phase
    uTruth[0] = (unsigned)tt_neg;
    uTruth[1] = uTruth[0];
    return Map_SuperTableLookupC(pLib, uTruth) != NULL;
}

static void RunEncoderClassifier( Map_MlContext_t * pCtx, std::vector<CutRec> & recs, float threshold ) {
    const int N = (int)recs.size();
    if ( N == 0 )
        return;

    for ( int base = 0; base < N; base += ML_BATCH_SIZE )
    {
        int bsz = std::min( ML_BATCH_SIZE, N - base );

        std::vector<int64_t> tt(bsz);
        for ( int i = 0; i < bsz; ++i )
            tt[i] = recs[base + i].tt_pos;

        auto ttTensor = ToTensor1I64( tt );

        auto encOut = pCtx->encoder.forward( { ttTensor } );
        auto emb    = ExtractTensor( encOut );

        auto clsOut = pCtx->classifier.forward( { emb } );
        auto logits = ExtractTensor( clsOut ).view({-1});
        auto scores = torch::sigmoid( logits ).contiguous();

        auto s = scores.accessor<float,1>();
        for ( int i = 0; i < bsz; ++i )
        {
            recs[base + i].score = s[i];
            recs[base + i].keep  = (s[i] >= threshold);
        }
    }

    float min_s = 1e9f, max_s = -1e9f, sum = 0.0f;
    for ( int i = 0; i < N; ++i ) {
        float s = recs[i].score;
        min_s = std::min(min_s, s);
        max_s = std::max(max_s, s);
        sum  += s;
    }
    Abc_Print(1, "Score stats: min=%.3f max=%.3f avg=%.3f\n", min_s, max_s, sum / N);
}

static void RunDelayPredictor( Map_MlContext_t * pCtx, std::vector<CutRec> & recs ){
    const int N = (int)recs.size();
    if ( N == 0 )
        return;
    
    for ( int base = 0; base < N; base += ML_BATCH_SIZE )
    {
        int bsz = std::min( ML_BATCH_SIZE, N - base );

        std::vector<int64_t> tt(bsz);
        std::vector<float>   feat(bsz * ML_FEAT_DIM);

        for ( int i = 0; i < bsz; ++i )
        {
            tt[i] = recs[base + i].tt_pos;
            std::memcpy( feat.data() + i * ML_FEAT_DIM, recs[base + i].feat, sizeof(float) * ML_FEAT_DIM );
        }

        auto ttTensor   = ToTensor1I64( tt );
        auto featTensor = ToTensor2F32( feat, bsz, ML_FEAT_DIM );

        auto out = pCtx->predictor.forward( { ttTensor, featTensor } );
        auto del = ExtractTensor( out ).view({-1}).contiguous();

        auto d = del.accessor<float,1>();
        for ( int i = 0; i < bsz; ++i )
            recs[base + i].delay = d[i];
    }
}

/* ---------- Sweep: DP arrival-time estimation + top-K selection ------------- */
static void RunSweep( Map_Man_t * pMan, std::vector<CutRec> & recs,
                      const std::vector<int> & nodeStart,
                      std::vector<bool> & skipNode, int nTopK )
{
    const int N = (int)pMan->vMapObjs->nSize;
    std::vector<float> nodeAvgArr( N, 0.0f );

    for ( int i = 0; i < N; ++i )
    {
        if ( skipNode[i] ) continue;

        Map_Node_t * pNode = (Map_Node_t *)pMan->vMapObjs->pArray[i];
        if ( !pNode || !Map_NodeIsAnd(pNode) ) continue;

        int base = nodeStart[i];
        int end  = nodeStart[i + 1];
        if ( base == end ) continue;

        /* Compute arrival per cut and split by implementable polarity */
        std::vector<std::pair<float,int>> posCuts, negCuts;
        for ( int r = base; r < end; ++r )
        {
            if ( !recs[r].keep ) continue;

            float maxLeafArr = 0.0f;
            Map_Cut_t * pCut = recs[r].pCut;
            for ( int leaf = 0; leaf < pCut->nLeaves; ++leaf )
            {
                Map_Node_t * pLeaf = Map_Regular( pCut->ppLeaves[leaf] );
                if ( pLeaf && pLeaf->Num >= 0 && pLeaf->Num < N )
                    maxLeafArr = std::max( maxLeafArr, nodeAvgArr[pLeaf->Num] );
            }
            float arr = recs[r].delay + maxLeafArr;

            unsigned uTruth[2];
            uTruth[0] = (unsigned)recs[r].tt_pos;
            uTruth[1] = uTruth[0];
            bool canPos = (Map_SuperTableLookupC(pMan->pSuperLib, uTruth) != NULL);

            uTruth[0] = (unsigned)recs[r].tt_neg;
            uTruth[1] = uTruth[0];
            bool canNeg = (Map_SuperTableLookupC(pMan->pSuperLib, uTruth) != NULL);

            if ( canPos ) posCuts.push_back({ arr, r });
            if ( canNeg ) negCuts.push_back({ arr, r });
        }

        /* Need at least one cut covering each phase */
        if ( posCuts.empty() || negCuts.empty() )
        {
            skipNode[i] = true;
            continue;
        }

        std::sort( posCuts.begin(), posCuts.end() );
        std::sort( negCuts.begin(), negCuts.end() );

        /* Guarantee best pos and best neg cut are kept */
        std::vector<int> selected;
        selected.push_back( posCuts[0].second );
        if ( negCuts[0].second != posCuts[0].second )
            selected.push_back( negCuts[0].second );

        /* Fill remaining slots from combined sorted list (no duplicates) */
        std::vector<std::pair<float,int>> allCuts = posCuts;
        allCuts.insert( allCuts.end(), negCuts.begin(), negCuts.end() );
        std::sort( allCuts.begin(), allCuts.end() );
        allCuts.erase( std::unique( allCuts.begin(), allCuts.end(),
            []( const std::pair<float,int> & a, const std::pair<float,int> & b ){
                return a.second == b.second;
            }), allCuts.end() );

        for ( auto & ac : allCuts )
        {
            if ( (int)selected.size() >= nTopK ) break;
            int idx = ac.second;
            if ( idx != posCuts[0].second && idx != negCuts[0].second )
                selected.push_back( idx );
        }

        /* Update keep flags and compute node's average arrival */
        for ( int r = base; r < end; ++r ) recs[r].keep = false;
        float sumArr = 0.0f;
        for ( int idx : selected )
        {
            recs[idx].keep = true;
            float maxLeafArr = 0.0f;
            Map_Cut_t * pCut = recs[idx].pCut;
            for ( int leaf = 0; leaf < pCut->nLeaves; ++leaf )
            {
                Map_Node_t * pLeaf = Map_Regular( pCut->ppLeaves[leaf] );
                if ( pLeaf && pLeaf->Num >= 0 && pLeaf->Num < N )
                    maxLeafArr = std::max( maxLeafArr, nodeAvgArr[pLeaf->Num] );
            }
            recs[idx].estArr = recs[idx].delay + maxLeafArr;
            sumArr += recs[idx].estArr;
        }
        nodeAvgArr[pNode->Num] = sumArr / (float)selected.size();
    }
}

/* ---------- PruneLists: rewrite each node's cut linked-list ------------------ */
static void PruneLists( Map_Man_t * pMan, std::vector<CutRec> & recs,
                        const std::vector<int> & nodeStart,
                        const std::vector<bool> & skipNode, int topK )
{
    for ( int i = 0; i < pMan->vMapObjs->nSize; ++i )
    {
        Map_Node_t * pNode = (Map_Node_t *)pMan->vMapObjs->pArray[i];
        if ( !pNode || !Map_NodeIsAnd(pNode) || !pNode->pCuts )
            continue;

        int b = nodeStart[i];
        int e = nodeStart[i + 1];
        if ( b == e ) continue;   /* no non-trivial cuts recorded */

        if ( skipNode[i] )
        {
            std::vector<std::pair<int,int>> order; /* (priority, cut index) */
            order.reserve( e - b );
            for ( int r = b; r < e; ++r )
            {
                bool impl = IsImplementable(pMan->pSuperLib, recs[r].tt_pos, recs[r].tt_neg);
                order.push_back({ impl ? 0 : 1, r });
            }
            std::stable_sort( order.begin(), order.end(),
                []( const std::pair<int,int> & a, const std::pair<int,int> & b ){
                    return a.first < b.first;
                });

            std::vector<Map_Cut_t *> keep;
            keep.reserve( topK );
            for ( auto & kv : order )
            {
                if ( (int)keep.size() >= topK ) break;
                keep.push_back( recs[kv.second].pCut );
            }

            if ( keep.empty() ) continue;   /* truly nothing – leave as-is */

            Map_Cut_t * pPrev = pNode->pCuts;
            pPrev->pNext = NULL;
            for ( Map_Cut_t * pCut : keep )
            {
                pPrev->pNext = pCut;
                pPrev = pCut;
            }
            pPrev->pNext = NULL;
            continue;
        }

        /* Normal ML-guided path: sort by (keep desc, estArr asc, delay asc, score desc) */
        std::sort( recs.begin() + b, recs.begin() + e,
            []( const CutRec & a, const CutRec & b )
            {
                if ( a.keep != b.keep )  return a.keep > b.keep;
                if ( a.estArr != b.estArr ) return a.estArr < b.estArr;
                if ( a.delay  != b.delay  ) return a.delay  < b.delay;
                return a.score > b.score;
            });

        std::vector<Map_Cut_t *> keep;
        keep.reserve( topK );
        for ( int r = b; r < e && (int)keep.size() < topK; ++r )
            if ( recs[r].keep )
                keep.push_back( recs[r].pCut );

        if ( keep.empty() ) continue;

        Map_Cut_t * pPrev = pNode->pCuts;
        pPrev->pNext = NULL;
        for ( Map_Cut_t * pCut : keep )
        {
            pPrev->pNext = pCut;
            pPrev = pCut;
        }
        pPrev->pNext = NULL;
    }
}

/* ---------- Context creation / destruction ---------------------------------- */
Map_MlContext_t * Map_MlContextCreate( const char * pModelDir )
{
    if ( !pModelDir || !pModelDir[0] )
        return NULL;

    auto * pCtx = new Map_MlContext_t();

    auto load = [&]( const char * name ) -> torch::jit::script::Module
    {
        std::string path = std::string(pModelDir) + "/" + name;
        auto m = torch::jit::load( path, torch::kCPU );
        m.eval();
        return m;
    };

    try
    {
        pCtx->encoder    = load( "encoder_scripted.pt" );
        pCtx->classifier = load( "classifier_scripted.pt" );
        pCtx->predictor  = load( "delay_predictor_scripted.pt" );
        pCtx->valid = true;
    }
    catch ( const c10::Error & e )
    {
        Abc_Print( -1, "MapperML: model load failed: %s\n", e.what() );
        delete pCtx;
        return NULL;
    }
    return pCtx;
}

void Map_MlContextFree( Map_MlContext_t * pCtx )
{
    delete pCtx;
}

void Map_MlParamsDefault( Map_MlParams_t * p )
{
    p->nTopK      = 10;
    p->fThreshold = 0.30f;
    p->fBeta      = 10.0f;
}

/* ---------- Main entry point ------------------------------------------------ */
int Map_MlFilterCuts( Map_Man_t * pMan, Map_MlContext_t * pCtx, const Map_MlParams_t * pParams )
{
    Abc_Print(1, "ML: Running cut filtering...\n");
    if ( !pMan || !pCtx || !pCtx->valid || !pParams )
        return 0;

    /* Compute global normalisation constants */
    int maxLevel  = Map_MappingGetMaxLevel( pMan );
    int maxFanout = 1;
    int maxCuts   = 1;

    for ( int i = 0; i < pMan->vMapObjs->nSize; ++i )
    {
        Map_Node_t * pNode = (Map_Node_t *)pMan->vMapObjs->pArray[i];
        if ( !pNode ) continue;
        Map_Node_t * pReg = Map_Regular( pNode );
        if ( pReg && pReg->nRefs > maxFanout )
            maxFanout = pReg->nRefs;
        if ( pReg && pReg->pCuts )
        {
            int cnt = 0;
            for ( Map_Cut_t * cc = pReg->pCuts->pNext; cc; cc = cc->pNext )
                ++cnt;
            if ( cnt > maxCuts )
                maxCuts = cnt;
        }
    }

    /* Collect all non-trivial cuts into flat vector */
    std::vector<CutRec> recs;
    std::vector<int>    nodeStart;
    recs.reserve( pMan->vMapObjs->nSize * 16 );

    CollectRecords( pMan, maxLevel, maxFanout, maxCuts, recs, nodeStart );
    if ( recs.empty() )
        return 1;

    Abc_Print(1, "ML: Total cuts = %d\n", (int)recs.size());

    /* ---- Phase 1: run classifier ---- */
    torch::InferenceMode guard;
    RunEncoderClassifier( pCtx, recs, pParams->fThreshold );

    int alive = 0;
    for ( const auto & r : recs )
        if ( r.keep ) alive++;
    Abc_Print(1, "ML: Alive cuts after classifier = %d\n", alive);

    /* ---- Phase 2: fallback for nodes where classifier found nothing ----
     * Use exact supergate-table lookup (both polarities).
     * BUG FIX: old code set uTruth[1] = uTruth[0]; correct value is 0.   */
    std::vector<bool> skipNode( pMan->vMapObjs->nSize, false );
    int fallbackNodes = 0, stillEmpty = 0;

    for ( int i = 0; i < pMan->vMapObjs->nSize; ++i )
    {
        int b = nodeStart[i];
        int e = nodeStart[i + 1];
        if ( b == e ) continue;

        bool any = false;
        for ( int r = b; r < e; ++r )
            if ( recs[r].keep ) { any = true; break; }

        if ( !any )
        {
            /* Classifier found nothing – fall back to exact table lookup */
            ++fallbackNodes;
            for ( int r = b; r < e; ++r )
                recs[r].keep = IsImplementable( pMan->pSuperLib, recs[r].tt_pos, recs[r].tt_neg);

            bool any2 = false;
            for ( int r = b; r < e; ++r )
                if ( recs[r].keep ) { any2 = true; break; }

            if ( !any2 )
            {
                /* Truly no implementable cut found – skip ML sweep for this node */
                skipNode[i] = true;
                ++stillEmpty;
            }
        }
    }

    Abc_Print(1, "ML: Fallback nodes (classifier miss) = %d, truly empty = %d\n",
              fallbackNodes, stillEmpty);

    /* ---- Phase 3: delay predictor ---- */
    RunDelayPredictor( pCtx, recs );

    /* ---- Phase 4: DP sweep – select top-K cuts per node ---- */
    RunSweep( pMan, recs, nodeStart, skipNode, pParams->nTopK );

    /* ---- Phase 5: rewrite cut linked-lists ---- */
    PruneLists( pMan, recs, nodeStart, skipNode, pParams->nTopK );

    /* Diagnostics */
    int totalKept = 0;
    for ( int i = 0; i < pMan->vMapObjs->nSize; ++i )
    {
        Map_Node_t * pNode = (Map_Node_t *)pMan->vMapObjs->pArray[i];
        if ( !pNode || !pNode->pCuts ) continue;
        int cnt = 0;
        for ( Map_Cut_t * c = pNode->pCuts->pNext; c; c = c->pNext )
            ++cnt;
        totalKept += cnt;
    }
    Abc_Print(1, "ML: Cuts after pruning = %d (was %d, %.1f%% reduction)\n",
              totalKept, (int)recs.size(),
              recs.empty() ? 0.0 : 100.0 * (1.0 - (double)totalKept / (double)recs.size()) );

    return 1;
}

ABC_NAMESPACE_IMPL_END