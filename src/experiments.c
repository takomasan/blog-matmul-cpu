#define _POSIX_C_SOURCE 200809L
#include "matmul.h"
#include "bench_common.h"
#include <os/log.h>
#include <os/signpost.h>

enum { MAX_CONFIGS = 64, REPEATS = 7 };
typedef struct { char name[48]; size_t mc, nc, kc; } config;

static size_t number(const char *s, size_t lo, size_t hi) {
    char *end;
    unsigned long x = strtoul(s, &end, 10);
    if (!*s || *end || *s == '-' || x < lo || x > hi) {
        fprintf(stderr, "invalid number: %s\n", s); exit(1);
    }
    return x;
}
static void call(const config *c, size_t M, size_t N, size_t K,
                 const float *A, const float *B, float *C) {
    matmul_tiled(M,N,K,A,B,C,c->mc ? c->mc : (M ? M : 1),
                 c->nc ? c->nc : (N ? N : 1), c->kc ? c->kc : (K ? K : 1));
}
static void exact(size_t count, const float *C, const float *G, const char *name) {
    if (memcmp(C,G,count*sizeof(float))) {
        for (size_t i = 0; i < count; ++i)
            if (memcmp(C+i,G+i,sizeof(float))) {
                fprintf(stderr, "%s differs from register FMA result at %zu: %.9g vs %.9g\n",
                        name,i,C[i],G[i]); exit(1);
            }
    }
}
static size_t grid(config *configs) {
    size_t count = 0;
    configs[count++] = (config){"register",0,0,0};
    const size_t ms[] = {32,64,128}, ns[] = {64,128,256}, ks[] = {64,128,256};
    for (size_t m = 0; m < 3; ++m)
        for (size_t n = 0; n < 3; ++n)
            for (size_t k = 0; k < 3; ++k) {
                config *c = &configs[count++];
                c->mc=ms[m]; c->nc=ns[n]; c->kc=ks[k];
                snprintf(c->name,sizeof(c->name),"tile_%zu_%zu_%zu",c->mc,c->nc,c->kc);
            }
    configs[count++] = (config){"mn_only",64,128,0};
    return count;
}
static void self_test(void) {
    config configs[MAX_CONFIGS]; size_t count = grid(configs);
    /* Includes incomplete SIMD/register/cache tiles and multiple KC chunks. */
    const size_t shapes[][3] = {
        {0,0,0},{0,7,5},{5,0,7},{3,129,0},{1,1,1},{1,9,7},
        {7,1,11},{3,7,5},{4,8,1},{5,9,13},{8,16,17},
        {63,127,127},{64,128,128},{65,129,129},{67,137,259},{129,65,257}
    };
    rng=0x12345678;
    for (size_t s = 0; s < 46; ++s) {
        size_t M,N,K;
        if (s < 16) { M=shapes[s][0]; N=shapes[s][1]; K=shapes[s][2]; }
        else { M=random32()%20; N=random32()%25; K=random32()%33; }
        float *A=allocate(M*K,sizeof(float)), *B=allocate(K*N,sizeof(float));
        float *C=allocate(M*N,sizeof(float)), *G=allocate(M*N,sizeof(float));
        double *R=allocate(M*N,sizeof(double)), *S=allocate(M*N,sizeof(double));
        fill(A,M*K); fill(B,K*N); reference(M,N,K,A,B,R,S);
        implementations[3].fn(M,N,K,A,B,G);
        verify(M*N,K,G,R,S,"original_register");
        for (size_t v=0; v<count; ++v) {
            for (size_t i=0; i<M*N; ++i) C[i]=NAN;
            call(&configs[v],M,N,K,A,B,C);
            verify(M*N,K,C,R,S,configs[v].name); exact(M*N,C,G,configs[v].name);
        }
        free(A); free(B); free(C); free(G); free(R); free(S);
    }
    fprintf(stderr,"PASS: 46 shapes x %zu runtime configurations; double reference + bitwise register match\n",count);
}
static size_t load_configs(const char *path, config *configs) {
    FILE *f=fopen(path,"r");
    if (!f) { perror(path); exit(1); }
    char line[256], name[48], m[32], n[32], k[32], extra[2]; size_t count=0;
    while (fgets(line,sizeof(line),f)) {
        if (line[0]=='#' || line[0]=='\n') continue;
        if (sscanf(line,"%47s %31s %31s %31s %1s",name,m,n,k,extra)!=4 || count==MAX_CONFIGS) {
            fprintf(stderr,"bad config row: %s",line); exit(1);
        }
        for (size_t v=0; v<count; ++v)
            if (!strcmp(name,configs[v].name)) { fprintf(stderr,"duplicate name\n"); exit(1); }
        config *c=&configs[count++];
        strcpy(c->name,name); c->mc=number(m,0,8192); c->nc=number(n,0,8192); c->kc=number(k,0,8192);
    }
    if (ferror(f) || fclose(f) || !count) { fprintf(stderr,"config read failed\n"); exit(1); }
    return count;
}
static void benchmark(size_t n, config *configs, size_t count, FILE *raw, FILE *summary) {
    float *A=allocate(n*n,sizeof(float)), *B=allocate(n*n,sizeof(float));
    float *C=allocate(n*n,sizeof(float)), *G=allocate(n*n,sizeof(float));
    double *R=allocate(n*n,sizeof(double)), *S=allocate(n*n,sizeof(double));
    /* Inputs depend only on N, not on phase, configuration count, or timing. */
    rng=0x12345678 ^ (uint32_t)n;
    fill(A,n*n); fill(B,n*n);
    fprintf(stderr,"N=%zu: double reference, %zu configurations\n",n,count);
    reference(n,n,n,A,B,R,S);
    implementations[3].fn(n,n,n,A,B,G); verify(n*n,n,G,R,S,"original_register");
    double times[MAX_CONFIGS][REPEATS], errors[MAX_CONFIGS]; size_t batches[MAX_CONFIGS];
    for (size_t v=0; v<count; ++v) {
        for (size_t i=0; i<n*n; ++i) C[i]=NAN;
        call(&configs[v],n,n,n,A,B,C);
        errors[v]=verify(n*n,n,C,R,S,configs[v].name); exact(n*n,C,G,configs[v].name);
        call(&configs[v],n,n,n,A,B,C);
        size_t batch=1;
        for (;;) {
            double start=now();
            for (size_t i=0; i<batch; ++i) call(&configs[v],n,n,n,A,B,C);
            if (now()-start>=0.010 || batch>=(1u<<20)) break;
            batch*=2;
        }
        batches[v]=batch;
    }
    rng=0x9e3779b9 ^ (uint32_t)n;
    for (int sample=0; sample<REPEATS; ++sample) {
        size_t order[MAX_CONFIGS];
        for (size_t v=0; v<count; ++v) order[v]=v;
        for (size_t v=count-1; v>0; --v) {
            size_t j=random32()%(v+1), t=order[v]; order[v]=order[j]; order[j]=t;
        }
        for (size_t pos=0; pos<count; ++pos) {
            size_t v=order[pos]; const config *c=&configs[v];
            call(c,n,n,n,A,B,C);
            double start=now();
            for (size_t i=0; i<batches[v]; ++i) call(c,n,n,n,A,B,C);
            double elapsed=(now()-start)/(double)batches[v]; times[v][sample]=elapsed;
            double e=verify(n*n,n,C,R,S,c->name); exact(n*n,C,G,c->name);
            if (e>errors[v]) errors[v]=e;
            fprintf(raw,"%zu,%s,%zu,%zu,%zu,%d,%zu,%zu,%.12g,%.9g,1\n",
                    n,c->name,c->mc,c->nc,c->kc,sample+1,pos+1,batches[v],elapsed,e);
            fflush(raw);
        }
        fprintf(stderr,"N=%zu: round %d/%d complete\n",n,sample+1,REPEATS);
    }
    for (size_t v=0; v<count; ++v) {
        qsort(times[v],REPEATS,sizeof(double),compare);
        const config *c=&configs[v]; double median=times[v][REPEATS/2];
        fprintf(summary,"%zu,%s,%zu,%zu,%zu,%.12g,%.9g,%.9g,%.12g,%.12g,1\n",
                n,c->name,c->mc,c->nc,c->kc,median*1e3,2.0*n*n*n/median/1e9,
                errors[v],times[v][0]*1e3,times[v][REPEATS-1]*1e3);
    }
    fflush(summary);
    free(A); free(B); free(C); free(G); free(R); free(S);
}
static void profile(size_t n, config c, double seconds) {
    float *A=allocate(n*n,sizeof(float)), *B=allocate(n*n,sizeof(float));
    float *C=allocate(n*n,sizeof(float));
    rng=0x12345678 ^ (uint32_t)n; fill(A,n*n); fill(B,n*n);
    call(&c,n,n,n,A,B,C); call(&c,n,n,n,A,B,C);
    os_log_t log=os_log_create("local.matmul-cpu",OS_LOG_CATEGORY_POINTS_OF_INTEREST);
    os_signpost_id_t signpost=os_signpost_id_generate(log);
    os_signpost_interval_begin(log,signpost,"matmul_profile","N=%zu MC=%zu NC=%zu KC=%zu",n,c.mc,c.nc,c.kc);
    double start=now(); size_t calls=0;
    do { call(&c,n,n,n,A,B,C); ++calls; } while (now()-start<seconds);
    double elapsed=now()-start;
    os_signpost_interval_end(log,signpost,"matmul_profile","calls=%zu",calls);
    double checksum=0;
    for (size_t i=0; i<n*n; ++i) checksum+=C[i];
    printf("n,mc,nc,kc,calls,elapsed_seconds,checksum\n%zu,%zu,%zu,%zu,%zu,%.9g,%.17g\n",
           n,c.mc,c.nc,c.kc,calls,elapsed,checksum);
    free(A); free(B); free(C);
}
int main(int argc, char **argv) {
    if (argc==7 && !strcmp(argv[1],"--profile")) {
        config c={"profile",number(argv[3],0,8192),number(argv[4],0,8192),number(argv[5],0,8192)};
        profile(number(argv[2],1,8192),c,(double)number(argv[6],1,3600)); return 0;
    }
    if (argc==2 && !strcmp(argv[1],"--test")) { self_test(); return 0; }
    if (argc<6 || strcmp(argv[1],"--run")) {
        fprintf(stderr,"Usage: %s --test | --run RAW.csv SUMMARY.csv CONFIGS.txt N [N ...] | --profile N MC NC KC SECONDS\n",argv[0]); return 1;
    }
    config configs[MAX_CONFIGS]; size_t count=load_configs(argv[4],configs);
    for (int i=5; i<argc; ++i) number(argv[i],1,8192);
    FILE *raw=fopen(argv[2],"w"), *summary=fopen(argv[3],"w");
    if (!raw || !summary) { perror("output"); return 1; }
    fprintf(raw,"n,configuration,mc,nc,kc,sample,position,batch,seconds_per_call,max_abs_error,bitwise_match\n");
    fprintf(summary,"n,configuration,mc,nc,kc,median_ms,gflops,max_abs_error,min_ms,max_ms,bitwise_match\n");
    for (int i=5; i<argc; ++i) benchmark(number(argv[i],1,8192),configs,count,raw,summary);
    int er=fclose(raw), es=fclose(summary);
    return er || es;
}
