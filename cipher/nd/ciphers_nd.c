/* Reference C implementations used for all experiments:
 *   EBA-v2  : 128-bit block, 128-bit key, 16 rounds (this work)
 *   Blowfish: 64-bit block (Schneier 1993), keyed here with 128-bit keys
 *   AES-128 : FIPS-197, portable T-table implementation (no hardware acceleration)
 * All three are plain portable C compiled with the same flags.                      */
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <time.h>
#include "pi_words.h"

/* ------------------------------------------------------------------ EBA-v2 */
typedef struct { uint64_t P[18]; uint32_t S[8][256]; uint64_t Win[2], Wout[2]; } eba_ctx;

static inline uint64_t eba_F(const eba_ctx *c, uint64_t x) {
    uint32_t A = ((c->S[0][x >> 56] + c->S[1][(x >> 48) & 0xFF]) ^ c->S[2][(x >> 40) & 0xFF]) + c->S[3][(x >> 32) & 0xFF];
    uint32_t B = ((c->S[4][(x >> 24) & 0xFF] + c->S[5][(x >> 16) & 0xFF]) ^ c->S[6][(x >> 8) & 0xFF]) + c->S[7][x & 0xFF];
    return ((uint64_t)(uint32_t)(A + B) << 32) | (uint32_t)(A + 2u * B);       /* pseudo-Hadamard transform */
}
static inline void eba_core_enc(const eba_ctx *c, uint64_t *l, uint64_t *r, int rounds) {
    uint64_t L = *l, R = *r, t;
    for (int i = 0; i < rounds; i++) { L ^= c->P[i]; R ^= eba_F(c, L); t = L; L = R; R = t; }
    t = L; L = R; R = t;
    R ^= c->P[16]; L ^= c->P[17];
    *l = L; *r = R;
}
static inline void eba_core_dec(const eba_ctx *c, uint64_t *l, uint64_t *r) {
    uint64_t L = *l, R = *r, t;
    L ^= c->P[17]; R ^= c->P[16];
    for (int i = 15; i >= 0; i--) { R ^= eba_F(c, L); L ^= c->P[i]; t = L; L = R; R = t; }
    t = L; L = R; R = t;
    *l = L; *r = R;
}
static inline uint64_t ld64(const uint8_t *p){ uint64_t v=0; for(int i=0;i<8;i++) v=(v<<8)|p[i]; return v; }
static inline void st64(uint8_t *p, uint64_t v){ for(int i=7;i>=0;i--){ p[i]=(uint8_t)v; v>>=8; } }

void eba_init(eba_ctx *c, const uint8_t key[16]) {
    for (int i = 0; i < 18; i++) c->P[i] = ((uint64_t)PI_WORDS[2*i] << 32) | PI_WORDS[2*i+1];
    for (int b = 0; b < 8; b++) for (int j = 0; j < 256; j++) c->S[b][j] = PI_WORDS[36 + 256*b + j];
    uint64_t kh = ld64(key), kl = ld64(key + 8);
    for (int i = 0; i < 18; i++) c->P[i] ^= (i % 2 == 0) ? kh : kl;
    uint64_t L = 0, R = 0, win[2], wout[2];
    eba_core_enc(c, &L, &R, 16); win[0] = L; win[1] = R;
    eba_core_enc(c, &L, &R, 16); wout[0] = L; wout[1] = R;
    for (int i = 0; i < 18; i += 2) { eba_core_enc(c, &L, &R, 16); c->P[i] = L; c->P[i+1] = R; }
    for (int b = 0; b < 8; b++) for (int j = 0; j < 256; j += 4) {
        eba_core_enc(c, &L, &R, 16);
        c->S[b][j] = (uint32_t)(L >> 32); c->S[b][j+1] = (uint32_t)L; c->S[b][j+2] = (uint32_t)(R >> 32); c->S[b][j+3] = (uint32_t)R;
    }
    c->Win[0] = win[0]; c->Win[1] = win[1]; c->Wout[0] = wout[0]; c->Wout[1] = wout[1];
}
void eba_enc_r(const eba_ctx *c, const uint8_t in[16], uint8_t out[16], int rounds) {
    uint64_t L = ld64(in) ^ c->Win[0], R = ld64(in + 8) ^ c->Win[1];
    eba_core_enc(c, &L, &R, rounds);
    st64(out, L ^ c->Wout[0]); st64(out + 8, R ^ c->Wout[1]);
}
void eba_enc(const eba_ctx *c, const uint8_t in[16], uint8_t out[16]) { eba_enc_r(c, in, out, 16); }
void eba_dec(const eba_ctx *c, const uint8_t in[16], uint8_t out[16]) {
    uint64_t L = ld64(in) ^ c->Wout[0], R = ld64(in + 8) ^ c->Wout[1];
    eba_core_dec(c, &L, &R);
    st64(out, L ^ c->Win[0]); st64(out + 8, R ^ c->Win[1]);
}

/* ---------------------------------------------------------------- Blowfish */
typedef struct { uint32_t P[18]; uint32_t S[4][256]; } bf_ctx;
static inline uint32_t bf_F(const bf_ctx *c, uint32_t x) {
    return ((c->S[0][x >> 24] + c->S[1][(x >> 16) & 0xFF]) ^ c->S[2][(x >> 8) & 0xFF]) + c->S[3][x & 0xFF];
}
static inline void bf_core_enc(const bf_ctx *c, uint32_t *l, uint32_t *r, int rounds) {
    uint32_t L = *l, R = *r, t;
    for (int i = 0; i < rounds; i++) { L ^= c->P[i]; R ^= bf_F(c, L); t = L; L = R; R = t; }
    t = L; L = R; R = t;
    R ^= c->P[16]; L ^= c->P[17];
    *l = L; *r = R;
}
static inline void bf_core_dec(const bf_ctx *c, uint32_t *l, uint32_t *r) {
    uint32_t L = *l, R = *r, t;
    L ^= c->P[17]; R ^= c->P[16];
    for (int i = 15; i >= 0; i--) { R ^= bf_F(c, L); L ^= c->P[i]; t = L; L = R; R = t; }
    t = L; L = R; R = t;
    *l = L; *r = R;
}
void bf_init(bf_ctx *c, const uint8_t *key, int keylen) {
    for (int i = 0; i < 18; i++) c->P[i] = PI_WORDS[i];
    for (int b = 0; b < 4; b++) for (int j = 0; j < 256; j++) c->S[b][j] = PI_WORDS[18 + 256*b + j];
    int k = 0;
    for (int i = 0; i < 18; i++) { uint32_t d = 0; for (int j = 0; j < 4; j++) { d = (d << 8) | key[k]; k = (k + 1) % keylen; } c->P[i] ^= d; }
    uint32_t L = 0, R = 0;
    for (int i = 0; i < 18; i += 2) { bf_core_enc(c, &L, &R, 16); c->P[i] = L; c->P[i+1] = R; }
    for (int b = 0; b < 4; b++) for (int j = 0; j < 256; j += 2) { bf_core_enc(c, &L, &R, 16); c->S[b][j] = L; c->S[b][j+1] = R; }
}
static inline uint32_t ld32(const uint8_t *p){ return ((uint32_t)p[0]<<24)|((uint32_t)p[1]<<16)|((uint32_t)p[2]<<8)|p[3]; }
static inline void st32(uint8_t *p, uint32_t v){ p[0]=v>>24; p[1]=v>>16; p[2]=v>>8; p[3]=v; }
void bf_enc_r(const bf_ctx *c, const uint8_t in[8], uint8_t out[8], int rounds) { uint32_t L = ld32(in), R = ld32(in+4); bf_core_enc(c,&L,&R,rounds); st32(out,L); st32(out+4,R); }
void bf_enc(const bf_ctx *c, const uint8_t in[8], uint8_t out[8]) { bf_enc_r(c, in, out, 16); }
void bf_dec(const bf_ctx *c, const uint8_t in[8], uint8_t out[8]) { uint32_t L = ld32(in), R = ld32(in+4); bf_core_dec(c,&L,&R); st32(out,L); st32(out+4,R); }

/* ----------------------------------------------------------------- AES-128 */
typedef struct { uint32_t ek[44], dk[44]; } aes_ctx;
static uint8_t SB[256], ISB[256]; static uint32_t Te[4][256], Td[4][256]; static int aes_ready = 0;
static uint8_t xt(uint8_t x){ return (uint8_t)((x<<1) ^ ((x&0x80)?0x1B:0)); }
static uint8_t gmul(uint8_t a, uint8_t b){ uint8_t p=0; while(b){ if(b&1) p^=a; a=xt(a); b>>=1; } return p; }
static uint32_t rotr8(uint32_t x){ return (x>>8)|(x<<24); }
static void aes_tables(void) {
    uint8_t p = 1, q = 1;
    do { p = p ^ (uint8_t)(p << 1) ^ ((p & 0x80) ? 0x1B : 0);
         q ^= q << 1; q ^= q << 2; q ^= q << 4; if (q & 0x80) q ^= 0x09;
         uint8_t x = q ^ ((q<<1)|(q>>7)) ^ ((q<<2)|(q>>6)) ^ ((q<<3)|(q>>5)) ^ ((q<<4)|(q>>4));
         SB[p] = x ^ 0x63; } while (p != 1);
    SB[0] = 0x63;
    for (int i = 0; i < 256; i++) ISB[SB[i]] = (uint8_t)i;
    for (int i = 0; i < 256; i++) {
        uint8_t s = SB[i];
        uint32_t t = ((uint32_t)xt(s) << 24) | ((uint32_t)s << 16) | ((uint32_t)s << 8) | (uint32_t)(xt(s) ^ s);
        Te[0][i] = t; Te[1][i] = rotr8(t); Te[2][i] = rotr8(rotr8(t)); Te[3][i] = rotr8(rotr8(rotr8(t)));
        uint8_t v = ISB[i];
        uint32_t d = ((uint32_t)gmul(v,14) << 24) | ((uint32_t)gmul(v,9) << 16) | ((uint32_t)gmul(v,13) << 8) | gmul(v,11);
        Td[0][i] = d; Td[1][i] = rotr8(d); Td[2][i] = rotr8(rotr8(d)); Td[3][i] = rotr8(rotr8(rotr8(d)));
    }
    aes_ready = 1;
}
void aes_init(aes_ctx *c, const uint8_t key[16]) {
    if (!aes_ready) aes_tables();
    uint32_t *w = c->ek; uint8_t rc = 1;
    for (int i = 0; i < 4; i++) w[i] = ld32(key + 4*i);
    for (int i = 4; i < 44; i++) {
        uint32_t t = w[i-1];
        if (i % 4 == 0) { t = (t << 8) | (t >> 24);
            t = ((uint32_t)SB[t>>24]<<24)|((uint32_t)SB[(t>>16)&0xFF]<<16)|((uint32_t)SB[(t>>8)&0xFF]<<8)|SB[t&0xFF];
            t ^= (uint32_t)rc << 24; rc = xt(rc); }
        w[i] = w[i-4] ^ t;
    }
    /* equivalent inverse cipher key schedule */
    for (int r = 0; r <= 10; r++) for (int j = 0; j < 4; j++) {
        uint32_t x = c->ek[4*(10-r)+j];
        if (r > 0 && r < 10) x = Td[0][SB[x>>24]] ^ Td[1][SB[(x>>16)&0xFF]] ^ Td[2][SB[(x>>8)&0xFF]] ^ Td[3][SB[x&0xFF]];
        c->dk[4*r+j] = x;
    }
}
void aes_enc(const aes_ctx *c, const uint8_t in[16], uint8_t out[16]) {
    const uint32_t *k = c->ek; uint32_t s0=ld32(in)^k[0], s1=ld32(in+4)^k[1], s2=ld32(in+8)^k[2], s3=ld32(in+12)^k[3], t0,t1,t2,t3;
    for (int r = 1; r < 10; r++) { k += 4;
        t0 = Te[0][s0>>24]^Te[1][(s1>>16)&0xFF]^Te[2][(s2>>8)&0xFF]^Te[3][s3&0xFF]^k[0];
        t1 = Te[0][s1>>24]^Te[1][(s2>>16)&0xFF]^Te[2][(s3>>8)&0xFF]^Te[3][s0&0xFF]^k[1];
        t2 = Te[0][s2>>24]^Te[1][(s3>>16)&0xFF]^Te[2][(s0>>8)&0xFF]^Te[3][s1&0xFF]^k[2];
        t3 = Te[0][s3>>24]^Te[1][(s0>>16)&0xFF]^Te[2][(s1>>8)&0xFF]^Te[3][s2&0xFF]^k[3];
        s0=t0; s1=t1; s2=t2; s3=t3; }
    k += 4;
    t0 = ((uint32_t)SB[s0>>24]<<24)|((uint32_t)SB[(s1>>16)&0xFF]<<16)|((uint32_t)SB[(s2>>8)&0xFF]<<8)|SB[s3&0xFF];
    t1 = ((uint32_t)SB[s1>>24]<<24)|((uint32_t)SB[(s2>>16)&0xFF]<<16)|((uint32_t)SB[(s3>>8)&0xFF]<<8)|SB[s0&0xFF];
    t2 = ((uint32_t)SB[s2>>24]<<24)|((uint32_t)SB[(s3>>16)&0xFF]<<16)|((uint32_t)SB[(s0>>8)&0xFF]<<8)|SB[s1&0xFF];
    t3 = ((uint32_t)SB[s3>>24]<<24)|((uint32_t)SB[(s0>>16)&0xFF]<<16)|((uint32_t)SB[(s1>>8)&0xFF]<<8)|SB[s2&0xFF];
    st32(out,t0^k[0]); st32(out+4,t1^k[1]); st32(out+8,t2^k[2]); st32(out+12,t3^k[3]);
}
void aes_dec(const aes_ctx *c, const uint8_t in[16], uint8_t out[16]) {
    const uint32_t *k = c->dk; uint32_t s0=ld32(in)^k[0], s1=ld32(in+4)^k[1], s2=ld32(in+8)^k[2], s3=ld32(in+12)^k[3], t0,t1,t2,t3;
    for (int r = 1; r < 10; r++) { k += 4;
        t0 = Td[0][s0>>24]^Td[1][(s3>>16)&0xFF]^Td[2][(s2>>8)&0xFF]^Td[3][s1&0xFF]^k[0];
        t1 = Td[0][s1>>24]^Td[1][(s0>>16)&0xFF]^Td[2][(s3>>8)&0xFF]^Td[3][s2&0xFF]^k[1];
        t2 = Td[0][s2>>24]^Td[1][(s1>>16)&0xFF]^Td[2][(s0>>8)&0xFF]^Td[3][s3&0xFF]^k[2];
        t3 = Td[0][s3>>24]^Td[1][(s2>>16)&0xFF]^Td[2][(s1>>8)&0xFF]^Td[3][s0&0xFF]^k[3];
        s0=t0; s1=t1; s2=t2; s3=t3; }
    k += 4;
    t0 = ((uint32_t)ISB[s0>>24]<<24)|((uint32_t)ISB[(s3>>16)&0xFF]<<16)|((uint32_t)ISB[(s2>>8)&0xFF]<<8)|ISB[s1&0xFF];
    t1 = ((uint32_t)ISB[s1>>24]<<24)|((uint32_t)ISB[(s0>>16)&0xFF]<<16)|((uint32_t)ISB[(s3>>8)&0xFF]<<8)|ISB[s2&0xFF];
    t2 = ((uint32_t)ISB[s2>>24]<<24)|((uint32_t)ISB[(s1>>16)&0xFF]<<16)|((uint32_t)ISB[(s0>>8)&0xFF]<<8)|ISB[s3&0xFF];
    t3 = ((uint32_t)ISB[s3>>24]<<24)|((uint32_t)ISB[(s2>>16)&0xFF]<<16)|((uint32_t)ISB[(s1>>8)&0xFF]<<8)|ISB[s0&0xFF];
    st32(out,t0^k[0]); st32(out+4,t1^k[1]); st32(out+8,t2^k[2]); st32(out+12,t3^k[3]);
}

/* ------------------------------------------------- generic cipher interface */
enum { C_EBA = 0, C_BF = 1, C_AES = 2 };
typedef union { eba_ctx e; bf_ctx b; aes_ctx a; } any_ctx;
int cipher_block_bytes(int id) { return id == C_BF ? 8 : 16; }
static void c_init(int id, any_ctx *c, const uint8_t key[16]) { if (id==C_EBA) eba_init(&c->e,key); else if (id==C_BF) bf_init(&c->b,key,16); else aes_init(&c->a,key); }
static inline void c_enc(int id, const any_ctx *c, const uint8_t *in, uint8_t *out) { if (id==C_EBA) eba_enc(&c->e,in,out); else if (id==C_BF) bf_enc(&c->b,in,out); else aes_enc(&c->a,in,out); }
static inline void c_dec(int id, const any_ctx *c, const uint8_t *in, uint8_t *out) { if (id==C_EBA) eba_dec(&c->e,in,out); else if (id==C_BF) bf_dec(&c->b,in,out); else aes_dec(&c->a,in,out); }
/* reduced-round encryption (EBA and Blowfish only; rounds<=0 or AES -> full cipher) */
static inline void c_enc_r(int id, const any_ctx *c, const uint8_t *in, uint8_t *out, int rounds) {
    if (rounds <= 0 || id == C_AES) { c_enc(id,c,in,out); return; }
    if (id==C_EBA) eba_enc_r(&c->e,in,out,rounds); else bf_enc_r(&c->b,in,out,rounds);
}

/* --------------------------------------------- deterministic PRNG (xoshiro256**) */
typedef struct { uint64_t s[4]; } rng_t;
static uint64_t splitmix(uint64_t *x){ uint64_t z=(*x+=0x9E3779B97F4A7C15ULL); z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL; z=(z^(z>>27))*0x94D049BB133111EBULL; return z^(z>>31); }
static void rng_seed(rng_t *r, uint64_t seed){ for(int i=0;i<4;i++) r->s[i]=splitmix(&seed); }
static inline uint64_t rotl64(uint64_t x,int k){ return (x<<k)|(x>>(64-k)); }
static inline uint64_t rng_next(rng_t *r){ uint64_t *s=r->s, res=rotl64(s[1]*5,7)*9, t=s[1]<<17; s[2]^=s[0]; s[3]^=s[1]; s[1]^=s[2]; s[0]^=s[3]; s[2]^=t; s[3]=rotl64(s[3],45); return res; }
static void rng_bytes(rng_t *r, uint8_t *p, int n){ for(int i=0;i<n;i+=8){ uint64_t v=rng_next(r); for(int j=0;j<8&&i+j<n;j++){ p[i+j]=(uint8_t)v; v>>=8; } } }
static inline int popc(const uint8_t *a, const uint8_t *b, int n){ int c=0; for(int i=0;i<n;i++) c+=__builtin_popcount(a[i]^b[i]); return c; }
static inline void flipbit(uint8_t *p, int bit){ p[bit>>3] ^= (uint8_t)(0x80 >> (bit & 7)); }
static inline int getbit(const uint8_t *p, int bit){ return (p[bit>>3] >> (7 - (bit & 7))) & 1; }

/* ------------------------------------------------------------- self tests */
/* returns 0 if every known-answer test passes; EBA vectors are those of the Python prototype */
static int hexeq(const uint8_t *b, int n, const char *hex){ static const char *d="0123456789ABCDEF"; for(int i=0;i<n;i++){ if(d[b[i]>>4]!=hex[2*i]||d[b[i]&15]!=hex[2*i+1]) return 0; } return 1; }
int self_test(void) {
    int fail = 0; uint8_t k[16], p[16], c[16], d[16];
    { bf_ctx b; memset(k,0,8); memset(p,0,8); bf_init(&b,k,8); bf_enc(&b,p,c); if(!hexeq(c,8,"4EF997456198DD78")) fail|=1;
      memset(k,0xFF,8); memset(p,0xFF,8); bf_init(&b,k,8); bf_enc(&b,p,c); if(!hexeq(c,8,"51866FD5B85ECB8A")) fail|=1;
      memset(k,0,8); k[0]=0x30; memset(p,0,8); p[0]=0x10; p[7]=0x01; bf_init(&b,k,8); bf_enc(&b,p,c); if(!hexeq(c,8,"7D856F9A613063F2")) fail|=1;
      bf_dec(&b,c,d); if(memcmp(d,p,8)) fail|=1; }
    { aes_ctx a; for(int i=0;i<16;i++){ k[i]=(uint8_t)i; p[i]=(uint8_t)(i*0x11); } aes_init(&a,k); aes_enc(&a,p,c);
      if(!hexeq(c,16,"69C4E0D86A7B0430D8CDB78070B4C55A")) fail|=2; aes_dec(&a,c,d); if(memcmp(d,p,16)) fail|=2; }
    { eba_ctx e; for(int i=0;i<16;i++) k[i]=(uint8_t)i; eba_init(&e,k); memset(p,0,16); eba_enc(&e,p,c);
      if(!hexeq(c,16,"8C940BE4F138BE269CB715DF59877D27")) fail|=4; eba_dec(&e,c,d); if(memcmp(d,p,16)) fail|=4;
      const uint8_t p2[16]={0x01,0x23,0x45,0x67,0x89,0xAB,0xCD,0xEF,0xFE,0xDC,0xBA,0x98,0x76,0x54,0x32,0x10}; eba_enc(&e,p2,c);
      if(!hexeq(c,16,"3A9955C2E9AAC27838DEC8E91F317A9D")) fail|=4; eba_dec(&e,c,d); if(memcmp(d,p2,16)) fail|=4; }
    return fail;
}
/* round trip on n random blocks under n/100 random keys; returns number of failures */
long round_trip(int id, uint64_t seed, long n) {
    rng_t r; rng_seed(&r, seed); any_ctx c; uint8_t k[16], p[16], x[16], d[16]; long bad = 0; int nb = cipher_block_bytes(id);
    for (long i = 0; i < n; i++) { if (i % 100 == 0) { rng_bytes(&r,k,16); c_init(id,&c,k); }
        rng_bytes(&r,p,nb); c_enc(id,&c,p,x); c_dec(id,&c,x,d); if (memcmp(p,d,nb)) bad++; }
    return bad;
}
void encrypt_one(int id, const uint8_t key[16], const uint8_t *in, uint8_t *out) { any_ctx c; c_init(id,&c,key); c_enc(id,&c,in,out); }

/* ------------------------------------------------------------ experiments */
/* Plaintext avalanche: random key (renewed every per_key trials), random block, flip one random bit. */
void exp_avalanche_pt(int id, uint64_t seed, long n, int per_key, int rounds, uint16_t *dist) {
    rng_t r; rng_seed(&r, seed); any_ctx c; uint8_t k[16], p[16], q[16], x[16], y[16]; int nb = cipher_block_bytes(id);
    for (long i = 0; i < n; i++) { if (i % per_key == 0) { rng_bytes(&r,k,16); c_init(id,&c,k); }
        rng_bytes(&r,p,nb); memcpy(q,p,nb); flipbit(q, (int)(rng_next(&r) % (unsigned)(nb*8)));
        c_enc_r(id,&c,p,x,rounds); c_enc_r(id,&c,q,y,rounds); dist[i] = (uint16_t)popc(x,y,nb); }
}
/* Key avalanche: random 128-bit key and block, flip one random key bit. */
void exp_avalanche_key(int id, uint64_t seed, long n, uint16_t *dist) {
    rng_t r; rng_seed(&r, seed); any_ctx c, c2; uint8_t k[16], k2[16], p[16], x[16], y[16]; int nb = cipher_block_bytes(id);
    for (long i = 0; i < n; i++) { rng_bytes(&r,k,16); memcpy(k2,k,16); flipbit(k2,(int)(rng_next(&r)%128)); rng_bytes(&r,p,nb);
        c_init(id,&c,k); c_init(id,&c2,k2); c_enc(id,&c,p,x); c_enc(id,&c2,p,y); dist[i] = (uint16_t)popc(x,y,nb); }
}
/* Key sensitivity: encrypt under K, decrypt under K with one bit flipped; distance to the true plaintext. */
void exp_key_sensitivity(int id, uint64_t seed, long n, uint16_t *dist) {
    rng_t r; rng_seed(&r, seed); any_ctx c, c2; uint8_t k[16], k2[16], p[16], x[16], d[16]; int nb = cipher_block_bytes(id);
    for (long i = 0; i < n; i++) { rng_bytes(&r,k,16); memcpy(k2,k,16); flipbit(k2,(int)(rng_next(&r)%128)); rng_bytes(&r,p,nb);
        c_init(id,&c,k); c_init(id,&c2,k2); c_enc(id,&c,p,x); c_dec(id,&c2,x,d); dist[i] = (uint16_t)popc(p,d,nb); }
}
/* SAC matrix: counts[i*nbits+j] = #samples where flipping input bit i flips output bit j.
 * lin[i*nbits+j] = #samples where plaintext bit i equals ciphertext bit j (single-bit linear correlation). */
void exp_sac_pt(int id, uint64_t seed, long n, int per_key, int rounds, uint32_t *counts, uint32_t *lin) {
    rng_t r; rng_seed(&r, seed); any_ctx c; uint8_t k[16], p[16], q[16], x[16], y[16]; int nb = cipher_block_bytes(id), nbits = nb*8;
    memset(counts, 0, sizeof(uint32_t)*nbits*nbits); if (lin) memset(lin, 0, sizeof(uint32_t)*nbits*nbits);
    for (long s = 0; s < n; s++) { if (s % per_key == 0) { rng_bytes(&r,k,16); c_init(id,&c,k); }
        rng_bytes(&r,p,nb); c_enc_r(id,&c,p,x,rounds);
        if (lin) for (int i = 0; i < nbits; i++) { int pi = getbit(p,i); uint32_t *row = lin + i*nbits; for (int j = 0; j < nbits; j++) row[j] += (getbit(x,j) == pi); }
        for (int i = 0; i < nbits; i++) { memcpy(q,p,nb); flipbit(q,i); c_enc_r(id,&c,q,y,rounds);
            uint32_t *row = counts + i*nbits; for (int j = 0; j < nbits; j++) row[j] += getbit(x,j) ^ getbit(y,j); } }
}
/* Key SAC: counts[i*nbits+j] = #samples where flipping key bit i (0..127) flips output bit j. */
void exp_sac_key(int id, uint64_t seed, long n, uint32_t *counts) {
    rng_t r; rng_seed(&r, seed); any_ctx c; uint8_t k[16], k2[16], p[16], x[16], y[16]; int nb = cipher_block_bytes(id), nbits = nb*8;
    memset(counts, 0, sizeof(uint32_t)*128*nbits);
    for (long s = 0; s < n; s++) { rng_bytes(&r,k,16); rng_bytes(&r,p,nb); c_init(id,&c,k); c_enc(id,&c,p,x);
        for (int i = 0; i < 128; i++) { memcpy(k2,k,16); flipbit(k2,i); c_init(id,&c,k2); c_enc(id,&c,p,y);
            uint32_t *row = counts + i*nbits; for (int j = 0; j < nbits; j++) row[j] += getbit(x,j) ^ getbit(y,j); } }
}
/* BIC: for input bit i, pair[i][j][k] = #samples where output bits j and k both flip (j<k); single[i][j] = #flips of j. */
void exp_bic(int id, uint64_t seed, long n, int per_key, uint32_t *single, uint32_t *pair) {
    rng_t r; rng_seed(&r, seed); any_ctx c; uint8_t k[16], p[16], q[16], x[16], y[16]; int nb = cipher_block_bytes(id), nbits = nb*8; int idx[128];
    memset(single,0,sizeof(uint32_t)*nbits*nbits); memset(pair,0,sizeof(uint32_t)*(size_t)nbits*nbits*nbits);
    for (long s = 0; s < n; s++) { if (s % per_key == 0) { rng_bytes(&r,k,16); c_init(id,&c,k); }
        rng_bytes(&r,p,nb); c_enc(id,&c,p,x);
        for (int i = 0; i < nbits; i++) { memcpy(q,p,nb); flipbit(q,i); c_enc(id,&c,q,y); int m = 0;
            for (int j = 0; j < nbits; j++) if (getbit(x,j) ^ getbit(y,j)) idx[m++] = j;
            uint32_t *sg = single + i*nbits, *pr = pair + (size_t)i*nbits*nbits;
            for (int a = 0; a < m; a++) { sg[idx[a]]++; uint32_t *row = pr + (size_t)idx[a]*nbits; for (int b = a+1; b < m; b++) row[idx[b]]++; } } }
}

/* ----------------------------------------- bit streams for NIST SP 800-22 tests
 * type 0: CTR keystream (random key per stream, counter 0,1,2,...)
 * type 1: plaintext avalanche (random key; random blocks; E(P) xor E(P^e_i) for every bit i)
 * type 2: key avalanche (zero plaintext; random keys; E_K(0) xor E_{K^e_i}(0) for every key bit i)
 * type 3: low-density plaintexts (random key; all blocks of Hamming weight 0,1,2,3,... in order)
 * type 4: CBC chaining (random key, zero IV, all-zero plaintext)
 * rounds > 0 selects a reduced-round variant (EBA / Blowfish).                           */
static void next_combination(int *comb, int w, int nbits, int *done) { int i = w - 1; while (i >= 0 && comb[i] == nbits - w + i) i--; if (i < 0) { *done = 1; return; } comb[i]++; for (int j = i+1; j < w; j++) comb[j] = comb[j-1] + 1; }
void gen_stream(int id, int type, int rounds, uint64_t seed, long nbytes, uint8_t *out) {
    rng_t r; rng_seed(&r, seed); any_ctx c, c2; uint8_t k[16], k2[16], p[16], q[16], x[16], y[16]; int nb = cipher_block_bytes(id), nbits = nb*8; long pos = 0;
    rng_bytes(&r,k,16); c_init(id,&c,k);
    if (type == 0) { for (uint64_t ctr = 0; pos < nbytes; ctr++) { memset(p,0,16); uint64_t v = ctr; for (int i = nb-1; i >= 0 && v; i--) { p[i] = (uint8_t)v; v >>= 8; }
            c_enc_r(id,&c,p,x,rounds); for (int i = 0; i < nb && pos < nbytes; i++) out[pos++] = x[i]; } }
    else if (type == 1) { while (pos < nbytes) { rng_bytes(&r,p,nb); c_enc_r(id,&c,p,x,rounds);
            for (int b = 0; b < nbits && pos < nbytes; b++) { memcpy(q,p,nb); flipbit(q,b); c_enc_r(id,&c,q,y,rounds); for (int i = 0; i < nb && pos < nbytes; i++) out[pos++] = x[i]^y[i]; } } }
    else if (type == 2) { memset(p,0,16); while (pos < nbytes) { rng_bytes(&r,k,16); c_init(id,&c,k); c_enc_r(id,&c,p,x,rounds);
            for (int b = 0; b < 128 && pos < nbytes; b++) { memcpy(k2,k,16); flipbit(k2,b); c_init(id,&c2,k2); c_enc_r(id,&c2,p,y,rounds); for (int i = 0; i < nb && pos < nbytes; i++) out[pos++] = x[i]^y[i]; } } }
    else if (type == 3) { for (int w = 0; w <= nbits && pos < nbytes; w++) { int comb[128], done = 0; for (int i = 0; i < w; i++) comb[i] = i;
            while (!done && pos < nbytes) { memset(p,0,16); for (int i = 0; i < w; i++) flipbit(p,comb[i]); c_enc_r(id,&c,p,x,rounds);
                for (int i = 0; i < nb && pos < nbytes; i++) out[pos++] = x[i]; if (w == 0) done = 1; else next_combination(comb,w,nbits,&done); } } }
    else { memset(x,0,16); while (pos < nbytes) { c_enc_r(id,&c,x,y,rounds); memcpy(x,y,nb); for (int i = 0; i < nb && pos < nbytes; i++) out[pos++] = x[i]; } }
}

/* ---------------------------------------------------- CBC mode and timing */
void cbc_encrypt(int id, const uint8_t key[16], const uint8_t *iv, const uint8_t *in, uint8_t *out, long nbytes) {
    any_ctx c; c_init(id,&c,key); int nb = cipher_block_bytes(id); uint8_t t[16]; const uint8_t *prev = iv;
    for (long o = 0; o < nbytes; o += nb) { for (int i = 0; i < nb; i++) t[i] = in[o+i] ^ prev[i]; c_enc(id,&c,t,out+o); prev = out+o; }
}
void cbc_decrypt(int id, const uint8_t key[16], const uint8_t *iv, const uint8_t *in, uint8_t *out, long nbytes) {
    any_ctx c; c_init(id,&c,key); int nb = cipher_block_bytes(id); uint8_t t[16], prev[16], cur[16]; memcpy(prev,iv,nb);
    for (long o = 0; o < nbytes; o += nb) { memcpy(cur,in+o,nb); c_dec(id,&c,cur,t); for (int i = 0; i < nb; i++) out[o+i] = t[i] ^ prev[i]; memcpy(prev,cur,nb); }
}
static inline double now_ns(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec*1e9 + ts.tv_nsec; }
/* what: 0 = key setup; 1 = CBC encrypt nbytes (key schedule excluded); 2 = CBC decrypt nbytes; 3 = key setup + CBC encrypt; 4 = key setup + CBC decrypt.
 * Each of the reps measurements times `inner` consecutive operations and stores ns per operation. */
void time_op(int id, int what, long nbytes, int reps, int inner, uint64_t seed, double *ns) {
    rng_t r; rng_seed(&r, seed); any_ctx c; int nb = cipher_block_bytes(id); uint8_t k[16], iv[16];
    uint8_t *in = malloc(nbytes + 16), *out = malloc(nbytes + 16), *tmp = malloc(nbytes + 16);
    rng_bytes(&r,k,16); rng_bytes(&r,iv,16); rng_bytes(&r,in,(int)nbytes); c_init(id,&c,k);
    volatile uint8_t sink = 0;
    for (int rep = -5; rep < reps; rep++) {             /* 5 warm-up measurements discarded */
        double t0 = now_ns();
        for (int it = 0; it < inner; it++) {
            if (what == 0 || what >= 3) { k[0] ^= (uint8_t)(it + 1); c_init(id,&c,k); }
            if (what == 1 || what == 3) { const uint8_t *prev = iv; uint8_t t[16];
                for (long o = 0; o < nbytes; o += nb) { for (int i = 0; i < nb; i++) t[i] = in[o+i] ^ prev[i]; c_enc(id,&c,t,out+o); prev = out+o; } sink ^= out[nbytes-1]; }
            if (what == 2 || what == 4) { uint8_t t[16]; const uint8_t *prev = iv;
                for (long o = 0; o < nbytes; o += nb) { c_dec(id,&c,in+o,t); for (int i = 0; i < nb; i++) tmp[o+i] = t[i] ^ prev[i]; prev = in+o; } sink ^= tmp[nbytes-1]; }
            if (what == 0) sink ^= ((uint8_t*)&c)[0];
        }
        double t1 = now_ns(); if (rep >= 0) ns[rep] = (t1 - t0) / inner;
    }
    free(in); free(out); free(tmp);
}
/* export key-dependent S-boxes (EBA: 8x256, Blowfish: 4x256) */
void get_sboxes(int id, const uint8_t key[16], uint32_t *out) { any_ctx c; c_init(id,&c,key); if (id==C_EBA) memcpy(out,c.e.S,sizeof(c.e.S)); else if (id==C_BF) memcpy(out,c.b.S,sizeof(c.b.S)); }
int ctx_bytes(int id) { return id==C_EBA ? (int)sizeof(eba_ctx) : id==C_BF ? (int)sizeof(bf_ctx) : (int)sizeof(aes_ctx); }

/* ------------------------------------------------------------- neural-distinguisher data (Gohr 2019 style)
 * n samples; sample i: fresh random key, random plaintext P; label y[i] = random bit.
 * y = 1: P' = P xor delta;  y = 0: P' random.  out[i] = E_r(P) || E_r(P')  (2 * block bytes).            */
void nd_pairs(int id, int rounds, uint64_t seed, long n, const uint8_t *delta, uint8_t *out, uint8_t *y) {
    rng_t r; rng_seed(&r, seed); int nb = cipher_block_bytes(id); uint8_t k[16], p[16], q[16], lab[8]; any_ctx c;
    for (long i = 0; i < n; i++) {
        rng_bytes(&r, k, 16); c_init(id, &c, k); rng_bytes(&r, p, nb); rng_bytes(&r, lab, 8); y[i] = lab[0] & 1;
        if (y[i]) { for (int j = 0; j < nb; j++) q[j] = p[j] ^ delta[j]; } else rng_bytes(&r, q, nb);
        c_enc_r(id, &c, p, out + i * 2 * nb, rounds); c_enc_r(id, &c, q, out + i * 2 * nb + nb, rounds);
    }
}
