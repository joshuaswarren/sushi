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
/* libc: the BSD names exist on Darwin only (src/sushibar/sushibar_proc.zig) */
int sysctl(const int *name, unsigned int namelen, void *oldp, size_t *oldlenp, const void *newp, size_t newlen) {
    (void)name; (void)namelen; (void)oldp; (void)oldlenp; (void)newp; (void)newlen;
    return unavailable_int();
}
int renamex_np(const char *from, const char *to, unsigned long flags) {
    (void)from; (void)to; (void)flags; return unavailable_int();
}
