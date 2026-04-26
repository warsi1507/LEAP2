#ifndef ABC__map__mapper__mapperML_h
#define ABC__map__mapper__mapperML_h

#ifdef __cplusplus
extern "C" {
#endif

    #include "map/mapper/mapperInt.h"

    typedef struct Map_MlContext_t_ Map_MlContext_t;

    typedef struct Map_MlParams_t_
    {
        int   nTopK;       /* cuts kept per node */
        float fThreshold;  /* classifier threshold */
        float fBeta;       /* optional rank weight */
    } Map_MlParams_t;

    /* TorchScript modules operations */
    Map_MlContext_t * Map_MlContextCreate( const char * pModelDir );
    void              Map_MlContextFree  ( Map_MlContext_t * pCtx );
    
    /* Defaults */
    void Map_MlParamsDefault( Map_MlParams_t * p );

    /* Main hook: prunes cut lists in-place */
    int  Map_MlFilterCuts( Map_Man_t * pMan, Map_MlContext_t * pCtx, const Map_MlParams_t * pParams );


#ifdef __cplusplus
}
#endif

#endif