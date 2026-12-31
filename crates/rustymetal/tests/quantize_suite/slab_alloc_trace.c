/* Trace requested allocation sizes in the isolated quantize_suite child.
 * dyld redirects calls from the child and leaves this dylib's libc calls intact.
 */
#include <errno.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

static pthread_mutex_t trace_lock = PTHREAD_MUTEX_INITIALIZER;

static void record(uintptr_t old, void *new, size_t size) {
    int saved_errno = errno;
    uint64_t thread = 0;
    pthread_threadid_np(NULL, &thread);
    char line[160];
    int len = snprintf(line, sizeof(line), "slab-alloc %" PRIu64 " %" PRIuPTR
                       " %" PRIuPTR " %zu\n", thread, old, (uintptr_t)new, size);
    if (len <= 0 || (size_t)len >= sizeof(line) ||
        write(STDERR_FILENO, line, (size_t)len) != len) {
        _exit(125);
    }
    errno = saved_errno;
}

static void record_new(void *ptr, size_t size) {
    if (ptr) {
        pthread_mutex_lock(&trace_lock);
        record(0, ptr, size);
        pthread_mutex_unlock(&trace_lock);
    }
}

static void *trace_malloc(size_t size) {
    void *ptr = malloc(size);
    record_new(ptr, size);
    return ptr;
}

static void *trace_calloc(size_t count, size_t size) {
    void *ptr = calloc(count, size);
    record_new(ptr, count * size);
    return ptr;
}

static int trace_posix_memalign(void **ptr, size_t alignment, size_t size) {
    int result = posix_memalign(ptr, alignment, size);
    if (result == 0) {
        record_new(*ptr, size);
    }
    return result;
}

static void *trace_realloc(void *ptr, size_t size) {
    // Keep reuse of the old address ordered after this event.
    pthread_mutex_lock(&trace_lock);
    uintptr_t old = (uintptr_t)ptr;
    void *new = realloc(ptr, size);
    if (new) {
        record(old, new, size);
    }
    pthread_mutex_unlock(&trace_lock);
    return new;
}

static void trace_free(void *ptr) {
    if (ptr) {
        pthread_mutex_lock(&trace_lock);
        record((uintptr_t)ptr, NULL, 0);
        pthread_mutex_unlock(&trace_lock);
    }
    free(ptr);
}

#define INTERPOSE(replacement, original)                                       \
    __attribute__((used, section("__DATA,__interpose")))                        \
    static const void *const hook_##original[] = {replacement, original}

INTERPOSE(trace_malloc, malloc);
INTERPOSE(trace_calloc, calloc);
INTERPOSE(trace_posix_memalign, posix_memalign);
INTERPOSE(trace_realloc, realloc);
INTERPOSE(trace_free, free);
