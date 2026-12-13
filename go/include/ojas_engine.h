#ifndef OJAS_ENGINE_H
#define OJAS_ENGINE_H

/* C-ABI entry points exported by ojas-gusset-engine (libgusset.a) alongside
 * the 17 Gusset runtime exports in gusset.h. */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int ojas_engine_init(void);
void ojas_engine_reset(void);
int ojas_set_model_root(const unsigned char *ptr, size_t len);
size_t ojas_take_last_error(unsigned char *dst, size_t cap);
uint64_t ojas_set_heap_ceiling(uint64_t bytes);

#ifdef __cplusplus
}
#endif

#endif /* OJAS_ENGINE_H */
