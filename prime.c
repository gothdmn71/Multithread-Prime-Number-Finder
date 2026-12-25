#include <errno.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define DEFAULT_LIMIT UINT64_C(1000000)
#define CHUNK_SIZE    UINT64_C(65536)
static inline void mark_composite(uint8_t *bits, uint64_t n)
{
    uint64_t idx = (n - 1) >> 1;
    bits[idx >> 3] |= (uint8_t)(1u << (idx & 7));
}

static inline int is_composite(const uint8_t *bits, uint64_t n)
{
    uint64_t idx = (n - 1) >> 1;
    return (bits[idx >> 3] >> (idx & 7)) & 1;
}

static uint64_t isqrt_u64(uint64_t n)
{
    if (n == 0) return 0;
    uint64_t x = n, y = (x + 1) >> 1;
    while (y < x) { x = y; y = (x + n / x) >> 1; }
    return x;
}

struct sieve_work {
    uint64_t limit;
    uint64_t *base_primes;
    size_t    base_count;
    uint8_t  *composite;
    atomic_uint_fast64_t next_chunk;
};

static void *mark_composites(void *arg)
{
    struct sieve_work *w = arg;
    uint64_t limit     = w->limit;
    uint64_t max_chunk = limit / CHUNK_SIZE;

    for (;;) {
        uint64_t chunk = atomic_fetch_add_explicit(
            &w->next_chunk, 1, memory_order_relaxed);
        if (chunk > max_chunk) break;

        uint64_t begin = chunk * CHUNK_SIZE;
        uint64_t end   = begin + CHUNK_SIZE - 1;
        if (end < begin || end > limit) end = limit;

        for (size_t i = 0; i < w->base_count; ++i) {
            uint64_t p  = w->base_primes[i];
            uint64_t p2 = p * p;
            if (p2 > end) break;

            uint64_t start;
            if (begin > p2) {
                uint64_t rem = begin % p;
                start = rem == 0 ? begin : begin + p - rem;
            } else {
                start = p2;
            }
            if (start > end) continue;
            if ((start & 1) == 0) {
                start += p;
                if (start > end) continue;
            }

            uint64_t step = p << 1;
            uint64_t m    = start;
            while (m <= end) {
                mark_composite(w->composite, m);
                if (m > end - step) break;
                m += step;
            }
        }
    }
    return NULL;
}

static uint64_t *generate_base_primes(uint64_t limit, size_t *count)
{
    *count = 0;
    if (limit < 9) return NULL;

    uint64_t root = isqrt_u64(limit);
    if (root < 3) return NULL;

    uint64_t n = (root - 1) / 2;
    size_t bytes = (size_t)((n + 7) / 8);
    uint8_t *sieve = calloc(bytes, 1);
    if (!sieve) return NULL;

    for (uint64_t i = 0; i < n; ++i) {
        if ((sieve[i >> 3] >> (i & 7)) & 1) continue;
        uint64_t p = 2 * i + 3;
        if (p <= root / p) {
            for (uint64_t j = p * p; j <= root; j += 2 * p) {
                uint64_t idx = (j - 3) >> 1;
                sieve[idx >> 3] |= (uint8_t)(1u << (idx & 7));
            }
        }
    }

    size_t cnt = 0;
    for (uint64_t i = 0; i < n; ++i)
        if (!((sieve[i >> 3] >> (i & 7)) & 1)) ++cnt;

    uint64_t *primes = malloc(cnt * sizeof(uint64_t));
    if (!primes) { free(sieve); return NULL; }

    size_t k = 0;
    for (uint64_t i = 0; i < n; ++i)
        if (!((sieve[i >> 3] >> (i & 7)) & 1))
            primes[k++] = 2 * i + 3;

    free(sieve);
    *count = cnt;
    return primes;
}

static void output_primes(const uint8_t *composite, uint64_t limit)
{
    fputs("2\n", stdout);
    if (limit < 3) return;

    char  buf[1 << 16];
    size_t pos = 0;

    uint64_t odd_count  = (limit - 1) / 2;
    size_t   byte_count = (size_t)((odd_count + 7) / 8);

    for (size_t b = 0; b < byte_count; ++b) {
        uint8_t byte = composite[b];
        if (byte == 0xFF) continue;

        for (int bit = 0; bit < 8; ++bit) {
            if ((byte >> bit) & 1) continue;
            uint64_t num = (uint64_t)((b << 3) | (uint64_t)bit) * 2 + 1;
            if (num > limit) goto done;
            if (num < 3) continue;

            char tmp[24];
            int len = snprintf(tmp, sizeof(tmp), "%" PRIu64 "\n", num);
            if (pos + (size_t)len > sizeof(buf)) {
                fwrite(buf, 1, pos, stdout);
                pos = 0;
            }
            memcpy(buf + pos, tmp, (size_t)len);
            pos += (size_t)len;
        }
    }
done:
    if (pos) fwrite(buf, 1, pos, stdout);
}

int main(int argc, char **argv)
{
    uint64_t limit = DEFAULT_LIMIT;
    size_t thread_count = (size_t)sysconf(_SC_NPROCESSORS_ONLN);
    if (thread_count == 0) thread_count = 1;

    if (argc > 1) {
        char *end = NULL; errno = 0;
        unsigned long long parsed = strtoull(argv[1], &end, 10);
        if (*argv[1] == '\0' || *end != '\0' || errno) {
            fprintf(stderr, "Invalid limit.\n"); return 1;
        }
        limit = (uint64_t)parsed;
    }
    if (argc > 2) {
        char *end = NULL; errno = 0;
        unsigned long pt = strtoul(argv[2], &end, 10);
        if (*argv[2] == '\0' || *end != '\0' || errno || pt == 0) {
            fprintf(stderr, "Number of threads must be > 0.\n"); return 1;
        }
        thread_count = (size_t)pt;
    }

    if (limit < 2) return 0;

    uint64_t max_chunks = limit / CHUNK_SIZE + 1;
    if ((uint64_t)thread_count > max_chunks) thread_count = (size_t)max_chunks;
    if (thread_count == 0) thread_count = 1;

    uint64_t odd_count = (limit >= 3) ? (limit - 1) / 2 : 0;
    uint64_t bc64 = (odd_count + 7) / 8;
    if (bc64 > SIZE_MAX) {
        fprintf(stderr, "Limit too large for this platform.\n"); return 1;
    }
    size_t byte_count = (size_t)bc64;
    if (byte_count == 0) byte_count = 1;

    uint8_t *composite = calloc(byte_count, 1);
    if (!composite) {
        fprintf(stderr, "Out of memory for sieve.\n"); return 1;
    }

    size_t   base_count  = 0;
    uint64_t *base_primes = generate_base_primes(limit, &base_count);

    struct sieve_work work = {
        .limit       = limit,
        .base_primes = base_primes,
        .base_count  = base_count,
        .composite   = composite,
        .next_chunk  = 0,
    };

    pthread_t *threads = calloc(thread_count, sizeof(*threads));
    if (!threads) { free(base_primes); free(composite); return 1; }

    for (size_t i = 0; i < thread_count; ++i) {
        if (pthread_create(&threads[i], NULL, mark_composites, &work) != 0) {
            for (size_t j = 0; j < i; ++j) pthread_join(threads[j], NULL);
            free(threads); free(base_primes); free(composite); return 1;
        }
    }
    for (size_t i = 0; i < thread_count; ++i) pthread_join(threads[i], NULL);

    output_primes(composite, limit);

    free(threads); free(base_primes); free(composite);
    return 0;
}