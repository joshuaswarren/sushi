/*
 * Apple-framework stubs, linked ONLY on non-macOS builds (build.zig adds this file
 * when the target is not macOS). Every Apple-framework symbol sushi references is
 * declared `extern "c"` somewhere in src/ and would fail to link on Linux; the call
 * sites are gated off Darwin at runtime and never reach them, but the linker still
 * needs the symbols. Each one answers "unavailable" (0 / -1), the same contract as
 * lib/ane/ane_stub.c for the ANE driver.
 *
 * Do NOT call any of these: off Darwin they only exist so the binary links.
 */
#include <stddef.h>

static int unavailable_int(void) { return -1; }

/* Metal / Objective-C runtime (src/device.zig, src/billing/machine.zig) */
void *MTLCreateSystemDefaultDevice(void) { return 0; }
void *object_getClass(void *obj) { return 0; }
void *class_getInstanceMethod(void *cls, void *sel) { return 0; }
const char *method_getTypeEncoding(void *m) { return 0; }
void objc_msgSend(void) {}
void *sel_registerName(const char *name) { return 0; }
void *objc_autoreleasePoolPush(void) { return 0; }
void objc_autoreleasePoolPop(void *pool) { (void)pool; }

/* Mach host/task statistics (src/status.zig) */
int mach_host_self(void) { return 0; }
unsigned long mach_task_self_ = 0;
int task_info(unsigned long task, unsigned long flavor, int *info, unsigned int *cnt) {
    (void)task; (void)flavor; (void)info; (void)cnt; return -1;
}
int host_statistics(unsigned long host, unsigned long flavor, int *info, unsigned int *cnt) {
    (void)host; (void)flavor; (void)info; (void)cnt; return -1;
}
int host_statistics64(unsigned long host, unsigned long flavor, int *info, unsigned int *cnt) {
    (void)host; (void)flavor; (void)info; (void)cnt; return -1;
}
int host_page_size(unsigned long host, unsigned long *out) {
    (void)host; (void)out; return -1;
}

/* sysctl (std.c declares it for every target; the kernel call only exists on Darwin) */
int sysctlbyname(const char *name, void *oldp, size_t *oldlenp, const void *newp, size_t newlen) {
    (void)name; (void)oldp; (void)oldlenp; (void)newp; (void)newlen;
    return unavailable_int();
}

/* IOKit / CoreFoundation (src/device.zig, src/status.zig) */
void *IOServiceMatching(const char *name) { (void)name; return 0; }
int IOServiceGetMatchingServices(unsigned long port, void *matching, unsigned int *iter) {
    (void)port; (void)matching; (void)iter; return -1;
}
unsigned long IOIteratorNext(unsigned long iter) { (void)iter; return 0; }
void *IORegistryEntryCreateCFProperty(unsigned long entry, const void *key, void *alloc, unsigned long opts) {
    (void)entry; (void)key; (void)alloc; (void)opts; return 0;
}
int IOObjectRelease(unsigned long obj) { (void)obj; return -1; }
size_t CFGetTypeID(const void *cf) { (void)cf; return 0; }
size_t CFNumberGetTypeID(void) { return 0; }
const void *CFStringCreateWithCString(void *alloc, const char *s, unsigned long enc) {
    (void)alloc; (void)s; (void)enc; return 0;
}
unsigned char CFNumberGetValue(const void *num, unsigned long typ, void *out) {
    (void)num; (void)typ; (void)out; return 0;
}
void CFRelease(const void *cf) { (void)cf; }

/* libproc (src/update.zig, src/sushibar/sushibar_proc.zig) */
int proc_listallpids(void *pids_buffer, int buffer_size) {
    (void)pids_buffer; (void)buffer_size; return 0;
}
int proc_listpids(unsigned long kind, unsigned long flavor, void *buffer, int buffer_size) {
    (void)kind; (void)flavor; (void)buffer; (void)buffer_size; return 0;
}
int proc_pidpath(int pid, void *buffer, unsigned long buffer_size) {
    (void)pid; (void)buffer; (void)buffer_size; return 0;
}
int proc_pidinfo(int pid, unsigned long flavor, unsigned long arg, void *buffer, int buffersize) {
    (void)pid; (void)flavor; (void)arg; (void)buffer; (void)buffersize; return 0;
}
int proc_pidfdinfo(int pid, int fd, unsigned long flavor, void *buffer, int buffersize) {
    (void)pid; (void)fd; (void)flavor; (void)buffer; (void)buffersize; return 0;
}
/* CoreFoundation / ObjC classes the IOKit paths walk (src/device.zig, src/status.zig,
 * src/billing/machine.zig): unavailable answers, the callers treat NULL as "no device". */
void *CFArrayCreateMutable(void *alloc, unsigned long capacity, const void *callBacks) {
    (void)alloc; (void)capacity; (void)callBacks; return 0;
}
void CFArrayAppendValue(void *array, const void *value) { (void)array; (void)value; }
unsigned long CFArrayGetCount(void *array) { (void)array; return 0; }
const void *CFArrayGetValueAtIndex(void *array, unsigned long idx) { (void)array; (void)idx; return 0; }
void *CFDictionaryCreateMutableCopy(void *alloc, unsigned long capacity, const void *theDict) {
    (void)alloc; (void)capacity; (void)theDict; return 0;
}
const void *CFDictionaryGetValue(const void *theDict, const void *key) { (void)theDict; (void)key; return 0; }
void CFDictionarySetValue(void *theDict, const void *key, const void *value) { (void)theDict; (void)key; (void)value; }
void *objc_getClass(const char *name) { (void)name; return 0; }
void *class_getClassMethod(void *cls, void *sel) { (void)cls; (void)sel; return 0; }
const char *CFStringGetCString(const void *theString, char *buffer, unsigned long bufferSize, unsigned long encoding) {
    (void)theString; (void)buffer; (void)bufferSize; (void)encoding; return 0;
}
/* CF callback tables are data symbols (src/energy.zig); never dereferenced off Darwin. */
static const void *cf_type_callbacks[5] = {0};
const void *kCFTypeArrayCallBacks = &cf_type_callbacks;
static const void *cf_type_dict_callbacks[6] = {0};
const void *kCFTypeDictionaryValueCallBacks = &cf_type_dict_callbacks;
/* Objective-C blocks runtime + the notify(3) daemon channel (src/status.zig) */
int _NSConcreteStackBlock[32] = {0};
unsigned int notify_register_check(const char *name, int *token) { (void)name; (void)token; return 1; }
unsigned int notify_get_state(int token, unsigned long long *state) { (void)token; (void)state; return 1; }
int proc_listpidspath(unsigned long kind, unsigned long flavor, const char *path, unsigned long pathflavor, void *buffer, int buffer_size) {
    (void)kind; (void)flavor; (void)path; (void)pathflavor; (void)buffer; (void)buffer_size; return 0;
}
/* APFS CoW clone (src/encoder/pack.zig): "unsupported" makes the caller copy. */
int clonefile(const char *from, const char *to, int flags) { (void)from; (void)to; (void)flags; return -1; }

/* MLX Metal-side introspection the macOS code reaches behind stream gates; off
 * Metal they must never run, and "no" is the true answer (src/mlx.zig, src/billing). */
void *_mlx_array_metal_buffer(const void *a) { (void)a; return 0; }
int _mlx_array_is_donatable(const void *a) { (void)a; return 0; }
void *mlx_get_external_memory(void) { return 0; }
unsigned long mlx_get_transient_peak(void) { return 0; }
void mlx_reset_transient_peak(void) {}
void mlx_set_transient_limit(unsigned long limit) { (void)limit; }
unsigned long mlx_metal_command_buffer_count(void) { return 0; }
void mlx_metal_set_max_mb_per_buffer(unsigned long mb) { (void)mb; }

/* Video-frame extraction is an AVFoundation .m implementation: off macOS the
 * media pipeline answers "extraction failed" (src/request_media.zig). */
int sushi_extract_video_frames(const unsigned char *data, unsigned long data_len, const char *ext,
                               double requested_fps, unsigned int max_frames, unsigned int default_max_frames,
                               unsigned int max_target_side, unsigned int max_edge, unsigned long long max_frame_pixels,
                               unsigned long long max_total_pixels, unsigned long long max_working_set_bytes,
                               unsigned long long max_extract_ms, void *out) {
    (void)data; (void)data_len; (void)ext; (void)requested_fps; (void)max_frames; (void)default_max_frames;
    (void)max_target_side; (void)max_edge; (void)max_frame_pixels; (void)max_total_pixels;
    (void)max_working_set_bytes; (void)max_extract_ms; (void)out;
    return -1; /* SUSHI_VIDEO_ERR (never OK) */
}
void sushi_free_video_frames(void *frames) { (void)frames; }

/* libc: the BSD names exist on Darwin only (src/sushibar/sushibar_proc.zig) */
int sysctl(const int *name, unsigned int namelen, void *oldp, size_t *oldlenp, const void *newp, size_t newlen) {
    (void)name; (void)namelen; (void)oldp; (void)oldlenp; (void)newp; (void)newlen;
    return unavailable_int();
}
int renamex_np(const char *from, const char *to, unsigned long flags) {
    (void)from; (void)to; (void)flags; return unavailable_int();
}
