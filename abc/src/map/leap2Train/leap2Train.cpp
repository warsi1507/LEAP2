#include <torch/torch.h>
#include <vector>
#include <cstdint>

#include "base/abc/abc.h"
#include "base/main/mainInt.h"
#include "map/mapper/mapperInt.h"
#include "misc/vec/vec.h"

ABC_NAMESPACE_IMPL_START

// Forward declarations
extern "C" {
    Map_Man_t* Abc_NtkToMap(Abc_Ntk_t*, double, int, void*);
    int Map_CanonComputeFast( Map_Man_t * p, int nVarsMax, int nVarsReal, unsigned uTruth[], unsigned char * puPhases, unsigned uTruthRes[] );
    void Map_TruthsCutOne( Map_Man_t * p, Map_Cut_t * pCut, unsigned uTruth[] );
}

/**
 * Extract static structural features for a given cut.
 * Returns a fixed-size vector of 18 floats: root (3) + up to 5 leaves (3 each) = 18.
 * Features per node: norm_level, norm_fanout, norm_num_cuts.
 */
static std::vector<float> extractCutFeaturesStatic(
    int maxLevel,
    int maxFanout,
    int maxCutsPerNode,
    Map_Node_t* pRoot,
    Map_Cut_t* pCut,
    int k = 5
) {
    const size_t FEAT_PER_NODE = 3;
    const size_t NUM_NODES = 1 + k;
    const size_t FEATURE_DIM = NUM_NODES * FEAT_PER_NODE;

    std::vector<float> features(FEATURE_DIM, 0.0f);

    // Basic input validation (same as original)
    if (!pRoot || !pCut) {
        Abc_Print(1, "\033[31m<error>:\033[0m NULL root or cut in extractCutFeaturesStatic\n");
        return {};
    }

    Map_Node_t* pRootReg = Map_Regular(pRoot);
    if (!pRootReg) {
        Abc_Print(1, "\033[31m<error>:\033[0m Regular root is NULL!\n");
        return {};
    }

    // Lambda to compute 3 static features for a single node
    auto computeNodeFeatures = [&](Map_Node_t* pReg, float* out) {
        out[0] = (float)pReg->Level / maxLevel;                      // norm_level
        out[1] = (float)pReg->nRefs / maxFanout;                     // norm_fanout
        // count non-trivial cuts for norm_num_cuts
        int cnt = 0;
        for (Map_Cut_t* cc = pReg->pCuts ? pReg->pCuts->pNext : nullptr; cc; cc = cc->pNext) cnt++;
        out[2] = (float)cnt / maxCutsPerNode; 
    };

    // Root features
    computeNodeFeatures(pRootReg, &features[0]);

    int nLeaves = pCut->nLeaves;
    if (nLeaves > k) {
        Abc_Print(1, "\033[33m<warning>:\033[0m cut has %d leaves, truncating to %d\n", nLeaves, k);
        nLeaves = k;
    }

    for (int i = 0; i < k; i++) {
        if (i < nLeaves) {
            Map_Node_t* pLeafRaw = pCut->ppLeaves[i];
            if (!pLeafRaw) {
                Abc_Print(1, "\033[31m<error>:\033[0m Leaf %d is NULL!\n", i);
                continue;
            }
            Map_Node_t* pLeafReg = Map_Regular(pLeafRaw);
            if (!pLeafReg) {
                Abc_Print(1, "\033[31m<error>:\033[0m Regular leaf %d is NULL!\n", i);
                continue;
            }
            computeNodeFeatures(pLeafReg, &features[(i+1) * FEAT_PER_NODE]);
        }
    }

    return features;
}


/**
 * ABC command: dump_training_data -o <output.pt>
 * Traverses the mapped network and saves cut data (truth table, features, delay, area, qor)
 * into a PyTorch tensor file.
 */
int Abc_CommandDumpTrainingData(Abc_Frame_t* pAbc, int argc, char** argv) {
    Abc_Ntk_t* pNtk = Abc_FrameReadNtk(pAbc);
    Mio_Library_t* pLib = (Mio_Library_t*)Abc_FrameReadLibGen();
    Map_SuperLib_t* pSuperLib = (Map_SuperLib_t*)Abc_FrameReadLibSuper();

    char* outFileName = nullptr;

    // --- Manual argument parsing to avoid issues with Extra_UtilGetopt ---
    for (int i = 1; i < argc; i++) {
        if (argv[i][0] == '-') {
            if (argv[i][1] == 'o' && argv[i][2] == '\0') {
                if (i + 1 < argc) {
                    outFileName = argv[i + 1];
                    i++; // skip the filename argument
                } else {
                    Abc_Print(-2, "Option -o requires an argument.\n");
                    return 1;
                }
            } else {
                Abc_Print(-2, "Unknown option: %s\n", argv[i]);
                Abc_Print(-2, "usage: dump_training_data -o <output.pt>\n");
                return 1;
            }
        } else {
            Abc_Print(-2, "Unexpected argument: %s\n", argv[i]);
            return 1;
        }
    }

    if (!outFileName || outFileName[0] == '\0') {
        Abc_Print(-1, "Output file required (use -o <file>).\n");
        return 1;
    }

    // --- Input validation ---
    if (!pNtk) {
        Abc_Print(-1, "No network loaded.\n");
        return 1;
    }
    if (!Abc_NtkIsStrash(pNtk)) {
        Abc_Print(-1, "Run strash first.\n");
        return 1;
    }
    if (!pLib) {
        Abc_Print(-1, "GENLIB not available.\n");
        return 1;
    }
    if (!pSuperLib) {
        Abc_Print(-1, "Supergate library not built.\n");
        return 1;
    }

    // Create mapping manager and run mapping
    Map_Man_t* pMan = Abc_NtkToMap(pNtk, -1, 1, nullptr);
    if (!pMan) {
        Abc_Print(-1, "Failed to create Map_Man.\n");
        return 1;
    }
    pMan->pSuperLib = pSuperLib;
    Map_Mapping(pMan);
    
    // Compute global stats (maxLevel, maxFanout)
    int maxFanout = 1;   // avoid division by zero

    for (int i = 0; i < pMan->vMapObjs->nSize; i++) {
        Map_Node_t* pNode = (Map_Node_t*)pMan->vMapObjs->pArray[i];
        if (!pNode) continue;
        Map_Node_t* pReg = Map_Regular(pNode);
        if (!pReg) continue;

        if (pReg->nRefs > maxFanout) maxFanout = pReg->nRefs;
    }

    for (int i = 0; i < pMan->nOutputs; i++) {
        Map_Node_t* pNode = pMan->pOutputs[i];
        if (!pNode) continue;
        Map_Node_t* pReg = Map_Regular(pNode);
        if (!pReg) continue;

        if (pReg->nRefs > maxFanout) maxFanout = pReg->nRefs;
    }

    int maxLevel = Map_MappingGetMaxLevel(pMan);
    if (maxLevel <= 0) maxLevel = 1;

    // Compute maxCutsPerNode (for norm_num_cuts feature)
    int maxCutsPerNode = 1;
    for (int i = 0; i < pMan->vMapObjs->nSize; i++) {
        Map_Node_t* pNode = (Map_Node_t*)pMan->vMapObjs->pArray[i];
        if (!pNode || !Map_NodeIsAnd(pNode) || !pNode->pCuts) continue;
        int cnt = 0;
        for (Map_Cut_t* cc = pNode->pCuts->pNext; cc; cc = cc->pNext) cnt++;
        if (cnt > maxCutsPerNode) maxCutsPerNode = cnt;
    }

    // Data collection vectors
    std::vector<int32_t> truthTables;
    std::vector<float> featuresFlat;
    std::vector<int> implementable;
    std::vector<float> delays;
    std::vector<float> normDelays;
    std::vector<float> areas;
    std::vector<float> normAreas;
    std::vector<float> combinedCost;

    long featureDim = 0;

    // Traverse all nodes and their cuts
    for (int i = 0; i < pMan->vMapObjs->nSize; i++) {
        Map_Node_t* pNode = (Map_Node_t*)pMan->vMapObjs->pArray[i];
        if (!pNode || !pNode->pCuts || !pNode->pCuts->pNext)
            continue;

        int cutCount = 1;
        for (Map_Cut_t* pCut = pNode->pCuts->pNext; pCut; pCut = pCut->pNext) {
            // Validate cut pointer (basic sanity check)
            if ((uintptr_t)pCut < 0x1000) {
                Abc_Print(1, "\033[31m<error>:\033[0m Corrupted cut pointer %p\n", pCut);
                break;
            }

            bool is_impl = false;
            float delay = -1.0f;
            float area = -1.0f;
            
            float best_delay = MAP_FLOAT_LARGE;
            float best_area  = MAP_FLOAT_LARGE;
            // Check both phases and pick the one with smallest delay
            for (int ph = 0; ph < 2; ++ph) {
                if (pCut->M[ph].pSuperBest != NULL) {
                    float cur_delay = MAP_MAX(pCut->M[ph].pSuperBest->tDelayMax.Rise,pCut->M[ph].pSuperBest->tDelayMax.Fall);
                    float cur_area = pCut->M[ph].pSuperBest->Area;

                    if (!is_impl || cur_delay < best_delay) {
                        best_delay = cur_delay;
                        best_area  = cur_area;
                        is_impl = true;
                    }
                }
            }
            if (is_impl) {
                delay = best_delay; 
                area  = best_area;
            }

            std::vector<float> feats = extractCutFeaturesStatic(maxLevel, maxFanout, maxCutsPerNode, pNode, pCut);
            if(feats.empty()) {
                Abc_Print(1, "\033[33m<warning>:\033[0m No valid features for cut %d\n", cutCount-1);
                cutCount++;
                continue;
            }
            if (featureDim == 0)
                featureDim = feats.size();
            else if ((long)feats.size() != featureDim) {
                Abc_Print(1, "\033[31m<error>:\033[0m Feature dimension mismatch (%ld vs %ld). Skipping cut.\n",
                          feats.size(), featureDim);
                cutCount++;
                continue;
            }

            //Compute N-canonical truth table
            unsigned uTruthRaw[2] = { 0, 0 };
            Map_TruthsCutOne(pMan, pCut, uTruthRaw);
            unsigned uTruthCanon[2] = { 0, 0 };
            unsigned char uPhases[32];
            int nVarsMax = pMan->nVarsMax;
            int nVarsReal = pCut->nLeaves;

            int status = Map_CanonComputeFast(pMan, nVarsMax, nVarsReal, uTruthRaw, uPhases, uTruthCanon);
            if (!status) {
                uTruthCanon[0] = (unsigned)pCut->uTruth;
            }
            
            truthTables.push_back((int32_t)uTruthCanon[0]);
            featuresFlat.insert(featuresFlat.end(), feats.begin(), feats.end());
            implementable.push_back(is_impl ? 1 : 0);
            delays.push_back(delay);
            normDelays.push_back(-1.0f);
            areas.push_back(area);
            normAreas.push_back(-1.0f);
            combinedCost.push_back(-1.0f);
            cutCount++;
        }
    }

    // Compute maximum delay among implementable cuts
    float max_delay = 0.0f;
    for (size_t i = 0; i < delays.size(); ++i) {
        if (implementable[i] && delays[i] > max_delay)
            max_delay = delays[i];
    }
    if (max_delay == 0.0f) max_delay = 1.0f;

    float max_area = 0.0f;
    for (size_t i = 0; i < areas.size(); ++i)
    {
        if (implementable[i] && areas[i] > max_area)
            max_area = areas[i];
    }
    if (max_area == 0.0f) max_area = 1.0f;

    float beta = 0.35f;

    // fill the normalized area and delay
    for (size_t i = 0; i < areas.size(); ++i)
    {
        if (implementable[i])
        {
            normDelays[i] = delays[i] / max_delay;
            normAreas[i] = areas[i] / max_area;
            combinedCost[i] = (1 - beta) * normDelays[i] + beta * normAreas[i];
        }
    }

    if (truthTables.empty()) {
        Abc_Print(-1, "No valid cuts found.\n");
        Map_ManFree(pMan);
        return 1;
    }

    long N = truthTables.size();
    Abc_Print(1, "\033[32mCollected %ld samples. Feature dimension: %ld\033[0m\n", N, featureDim);

    // Create tensors
    auto tt_tensor = torch::from_blob(truthTables.data(), {N}, torch::kInt32).clone();
    auto feat_tensor = torch::from_blob(featuresFlat.data(), {N, featureDim}, torch::kFloat32).clone();
    auto impl_tensor = torch::from_blob(implementable.data(), {N}, torch::kInt32).clone();
    auto delay_tensor = torch::from_blob(delays.data(), {N}, torch::kFloat32).clone();
    auto norm_delay_tensor = torch::from_blob(normDelays.data(), {N}, torch::kFloat32).clone();
    auto area_tensor = torch::from_blob(areas.data(), {N}, torch::kFloat32).clone();
    auto norm_area_tensor = torch::from_blob(normAreas.data(), {N}, torch::kFloat32).clone();
    auto combined_tensor = torch::from_blob(combinedCost.data(), {N}, torch::kFloat32).clone();
    
    // Save using OutputArchive
    try {
        torch::serialize::OutputArchive archive;
        archive.write("truth_tables", tt_tensor);
        archive.write("features", feat_tensor);
        archive.write("implementable", impl_tensor);
        archive.write("delays", delay_tensor);
        archive.write("normalized_delays", norm_delay_tensor);
        archive.write("areas", area_tensor);
        archive.write("normalized_areas", norm_area_tensor);
        archive.write("combined_cost", combined_tensor);
        archive.save_to(outFileName);
        Abc_Print(1, "\033[32mSaved %ld samples (features=%ld) to %s\033[0m\n", N, featureDim, outFileName);
    } catch (const c10::Error& e) {
        Abc_Print(-1, "Save failed: %s\n", e.what());
        Map_ManFree(pMan);
        return 1;
    }

    Map_ManFree(pMan);
    return 0;
}

ABC_NAMESPACE_IMPL_END

// Register command with ABC
extern "C" {
    void Leap2Train_Init(Abc_Frame_t* pAbc) {
        Cmd_CommandAdd(pAbc, "LEAP2", "dump_training_data",
            ABC_NAMESPACE_PREFIX Abc_CommandDumpTrainingData, 0);
    }
}