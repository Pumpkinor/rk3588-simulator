/*
 * User-space V4L2 compatibility layer for the RK3588 simulator.
 *
 * The application opens /dev/video0 and /dev/video1 exactly as it does on a
 * board.  This preload library turns those opens into a tiny V4L2 device that
 * returns the latest JPEG frame from SIM_VIDEO_DIR (video0.jpg/video1.jpg).
 * No application source is modified.
 *
 * Supported by OpenCV's V4L2 capture path:
 *   QUERYCAP, ENUM_FMT, G/S_FMT, ENUM_FRAMESIZES, G/S_PARM, REQBUFS,
 *   QUERYBUF, QBUF, DQBUF, STREAMON/OFF, G/S_CTRL, G/S_EXT_CTRLS, mmap/read/poll.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <linux/videodev2.h>
#include <linux/version.h>

#define MAX_FDS 128
#define MAX_BUFS 8
#define MAX_FRAME (16u * 1024u * 1024u)
#define SIM_DIR_DEFAULT "/run/sim/frames"

typedef struct {
    int used;
    int queued;
    void *mem;
    size_t length;
    size_t bytesused;
} FakeBuf;

typedef struct {
    int used;
    int dev;
    int streaming;
    int width;
    int height;
    uint32_t pixfmt;
    int nbufs;
    FakeBuf bufs[MAX_BUFS];
    int sequence;
    uint64_t next_frame_ns;
} FakeDev;

static uint64_t mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t frame_interval_ns(void) {
    static uint64_t interval = 0;
    if (!interval) {
        const char *env = getenv("SIM_CAMERA_FPS");
        int fps = env ? atoi(env) : 15;
        if (fps < 1) fps = 1;
        if (fps > 60) fps = 60;
        interval = 1000000000ULL / (uint64_t)fps;
    }
    return interval;
}

static FakeDev g_devs[MAX_FDS];
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;

static int (*real_open)(const char *, int, ...) = NULL;
static int (*real_open64)(const char *, int, ...) = NULL;
static int (*real_openat)(int, const char *, int, ...) = NULL;
static int (*real_close)(int) = NULL;
static int (*real_ioctl)(int, unsigned long, ...) = NULL;
static void *(*real_mmap)(void *, size_t, int, int, int, off_t) = NULL;
static int (*real_munmap)(void *, size_t) = NULL;
static int (*real_poll)(struct pollfd *, nfds_t, int) = NULL;
static ssize_t (*real_read)(int, void *, size_t) = NULL;
static int (*real_dup)(int) = NULL;
static int (*real_dup2)(int, int) = NULL;

static void resolve_symbols(void) {
    if (!real_open) real_open = dlsym(RTLD_NEXT, "open");
    if (!real_open64) real_open64 = dlsym(RTLD_NEXT, "open64");
    if (!real_openat) real_openat = dlsym(RTLD_NEXT, "openat");
    if (!real_close) real_close = dlsym(RTLD_NEXT, "close");
    if (!real_ioctl) real_ioctl = dlsym(RTLD_NEXT, "ioctl");
    if (!real_mmap) real_mmap = dlsym(RTLD_NEXT, "mmap");
    if (!real_munmap) real_munmap = dlsym(RTLD_NEXT, "munmap");
    if (!real_poll) real_poll = dlsym(RTLD_NEXT, "poll");
    if (!real_read) real_read = dlsym(RTLD_NEXT, "read");
    if (!real_dup) real_dup = dlsym(RTLD_NEXT, "dup");
    if (!real_dup2) real_dup2 = dlsym(RTLD_NEXT, "dup2");
}

static int parse_dev(const char *path) {
    if (!path || strncmp(path, "/dev/video", 10) != 0) return -1;
    char *end = NULL;
    long n = strtol(path + 10, &end, 10);
    if (!end || *end != '\0' || n < 0 || n >= 64) return -1;
    return (int)n;
}

static const char *frame_path(int dev, char *buf, size_t size) {
    const char *dir = getenv("SIM_VIDEO_DIR");
    if (!dir || !*dir) dir = SIM_DIR_DEFAULT;
    snprintf(buf, size, "%s/video%d.jpg", dir, dev);
    return buf;
}

static int read_frame(int dev, void *dst, size_t cap, size_t *out_len) {
    char path[512];
    frame_path(dev, path, sizeof(path));
    int fd = real_open ? real_open(path, O_RDONLY) : -1;
    if (fd < 0) return 0;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0 || (size_t)st.st_size > cap) {
        real_close(fd);
        return 0;
    }
    size_t want = (size_t)st.st_size;
    size_t got = 0;
    while (got < want) {
        ssize_t n = real_read(fd, (char *)dst + got, want - got);
        if (n <= 0) break;
        got += (size_t)n;
    }
    real_close(fd);
    if (got != want) return 0;
    *out_len = got;
    return 1;
}

static int fake_for_fd(int fd, FakeDev **out) {
    if (fd < 0 || fd >= MAX_FDS) return 0;
    if (!g_devs[fd].used) return 0;
    *out = &g_devs[fd];
    return 1;
}

static int sim_debug(void) {
    const char *v = getenv("V4L2SIM_DEBUG");
    return v && *v && strcmp(v, "0") != 0;
}

static int do_open(const char *path, int flags, mode_t mode, int is64) {
    resolve_symbols();
    int dev = parse_dev(path);
    if (dev < 0) {
        if (is64 && real_open64) return real_open64(path, flags, mode);
        return real_open(path, flags, mode);
    }
    int fd = real_open("/dev/zero", O_RDWR | O_NONBLOCK);
    if (sim_debug()) dprintf(2, "[v4l2sim] open %s -> fd %d\n", path, fd);
    if (fd < 0) return fd;
    if (fd >= MAX_FDS) {
        real_close(fd);
        errno = EMFILE;
        return -1;
    }
    pthread_mutex_lock(&g_lock);
    memset(&g_devs[fd], 0, sizeof(g_devs[fd]));
    g_devs[fd].used = 1;
    g_devs[fd].dev = dev;
    g_devs[fd].width = 3840;
    g_devs[fd].height = 3104;
    g_devs[fd].pixfmt = V4L2_PIX_FMT_MJPEG;
    pthread_mutex_unlock(&g_lock);
    return fd;
}

int open(const char *path, int flags, ...) {
    mode_t mode = 0;
    if (flags & O_CREAT) {
        va_list ap; va_start(ap, flags); mode = (mode_t)va_arg(ap, int); va_end(ap);
    }
    return do_open(path, flags, mode, 0);
}

int open64(const char *path, int flags, ...) {
    mode_t mode = 0;
    if (flags & O_CREAT) {
        va_list ap; va_start(ap, flags); mode = (mode_t)va_arg(ap, int); va_end(ap);
    }
    return do_open(path, flags, mode, 1);
}

int openat(int dirfd, const char *path, int flags, ...) {
    mode_t mode = 0;
    if (flags & O_CREAT) {
        va_list ap; va_start(ap, flags); mode = (mode_t)va_arg(ap, int); va_end(ap);
    }
    if (path && path[0] == '/') return do_open(path, flags, mode, 0);
    resolve_symbols();
    return real_openat(dirfd, path, flags, mode);
}

int dup(int oldfd) {
    resolve_symbols();
    int newfd = real_dup(oldfd);
    if (newfd >= 0 && oldfd >= 0 && oldfd < MAX_FDS && newfd < MAX_FDS) {
        pthread_mutex_lock(&g_lock);
        if (g_devs[oldfd].used) g_devs[newfd] = g_devs[oldfd];
        pthread_mutex_unlock(&g_lock);
    }
    return newfd;
}

int dup2(int oldfd, int newfd) {
    resolve_symbols();
    int ret = real_dup2(oldfd, newfd);
    if (ret >= 0 && oldfd >= 0 && oldfd < MAX_FDS && newfd >= 0 && newfd < MAX_FDS) {
        pthread_mutex_lock(&g_lock);
        if (g_devs[oldfd].used) g_devs[newfd] = g_devs[oldfd];
        pthread_mutex_unlock(&g_lock);
    }
    return ret;
}

int close(int fd) {
    resolve_symbols();
    if (fd >= 0 && fd < MAX_FDS) {
        pthread_mutex_lock(&g_lock);
        if (g_devs[fd].used) {
            memset(&g_devs[fd], 0, sizeof(g_devs[fd]));
            pthread_mutex_unlock(&g_lock);
            return real_close(fd);
        }
        pthread_mutex_unlock(&g_lock);
    }
    return real_close(fd);
}

static void fill_capture_format(FakeDev *d, struct v4l2_format *fmt) {
    if (fmt->fmt.pix.width > 0) d->width = (int)fmt->fmt.pix.width;
    if (fmt->fmt.pix.height > 0) d->height = (int)fmt->fmt.pix.height;
    memset(&fmt->fmt.pix, 0, sizeof(fmt->fmt.pix));
    fmt->type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt->fmt.pix.width = (uint32_t)d->width;
    fmt->fmt.pix.height = (uint32_t)d->height;
    fmt->fmt.pix.pixelformat = V4L2_PIX_FMT_MJPEG;
    fmt->fmt.pix.field = V4L2_FIELD_NONE;
    fmt->fmt.pix.bytesperline = 0;
    fmt->fmt.pix.sizeimage = MAX_FRAME;
    fmt->fmt.pix.colorspace = V4L2_COLORSPACE_SRGB;
}

static int handle_ioctl(int fd, unsigned long req, void *arg, FakeDev *d) {
    switch (req) {
        case VIDIOC_QUERYCAP: {
            struct v4l2_capability *cap = (struct v4l2_capability *)arg;
            memset(cap, 0, sizeof(*cap));
            strncpy((char *)cap->driver, "v4l2sim", sizeof(cap->driver) - 1);
            snprintf((char *)cap->card, sizeof(cap->card), "SIM Camera %d", d->dev);
            strncpy((char *)cap->bus_info, "usb-sim-1.1", sizeof(cap->bus_info) - 1);
            cap->version = KERNEL_VERSION(6, 0, 0);
            cap->capabilities = V4L2_CAP_VIDEO_CAPTURE | V4L2_CAP_STREAMING;
            cap->device_caps = cap->capabilities;
            return 0;
        }
        case VIDIOC_ENUM_FMT: {
            struct v4l2_fmtdesc *f = (struct v4l2_fmtdesc *)arg;
            if (f->index > 0) { errno = EINVAL; return -1; }
            memset(f, 0, sizeof(*f));
            f->index = 0;
            f->type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            f->flags = 0;
            f->pixelformat = V4L2_PIX_FMT_MJPEG;
            strcpy((char *)f->description, "Motion-JPEG");
            return 0;
        }
        case VIDIOC_G_FMT:
        case VIDIOC_S_FMT:
            fill_capture_format(d, (struct v4l2_format *)arg);
            return 0;
        case VIDIOC_ENUM_FRAMESIZES: {
            struct v4l2_frmsizeenum *fs = (struct v4l2_frmsizeenum *)arg;
            static const uint32_t sizes[][2] = {{3840,3104},{1920,1080},{1280,720}};
            if (fs->index >= 3) { errno = EINVAL; return -1; }
            fs->type = V4L2_FRMSIZE_TYPE_DISCRETE;
            fs->discrete.width = sizes[fs->index][0];
            fs->discrete.height = sizes[fs->index][1];
            return 0;
        }
        case VIDIOC_G_PARM: {
            struct v4l2_streamparm *p = (struct v4l2_streamparm *)arg;
            memset(&p->parm.capture, 0, sizeof(p->parm.capture));
            p->type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            p->parm.capture.capability = V4L2_CAP_TIMEPERFRAME;
            p->parm.capture.timeperframe.numerator = 1;
            p->parm.capture.timeperframe.denominator = 15;
            return 0;
        }
        case VIDIOC_S_PARM:
            return 0;
        case VIDIOC_REQBUFS: {
            struct v4l2_requestbuffers *r = (struct v4l2_requestbuffers *)arg;
            int count = (int)r->count;
            if (count < 1) count = 1;
            if (count > MAX_BUFS) count = MAX_BUFS;
            for (int i = 0; i < MAX_BUFS; i++) {
                if (d->bufs[i].mem) {
                    real_munmap(d->bufs[i].mem, d->bufs[i].length);
                    d->bufs[i].mem = NULL;
                }
                d->bufs[i].length = MAX_FRAME;
                d->bufs[i].bytesused = 0;
                d->bufs[i].queued = 1;
            }
            d->nbufs = count;
            r->count = count;
            r->type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            r->memory = V4L2_MEMORY_MMAP;
            return 0;
        }
        case VIDIOC_QUERYBUF: {
            struct v4l2_buffer *b = (struct v4l2_buffer *)arg;
            if (b->index >= (uint32_t)d->nbufs) { errno = EINVAL; return -1; }
            b->type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            b->memory = V4L2_MEMORY_MMAP;
            b->length = MAX_FRAME;
            b->m.offset = b->index * MAX_FRAME;
            b->bytesused = 0;
            return 0;
        }
        case VIDIOC_QBUF: {
            struct v4l2_buffer *b = (struct v4l2_buffer *)arg;
            if (b->index >= (uint32_t)d->nbufs) { errno = EINVAL; return -1; }
            d->bufs[b->index].queued = 1;
            return 0;
        }
        case VIDIOC_DQBUF: {
            struct v4l2_buffer *b = (struct v4l2_buffer *)arg;
            int index = -1;
            for (int i = 0; i < d->nbufs; i++) {
                if (d->bufs[i].queued) { index = i; break; }
            }
            if (index < 0) { errno = EAGAIN; return -1; }
            d->bufs[index].queued = 0;
            size_t got = 0;
            if (d->bufs[index].mem) {
                read_frame(d->dev, d->bufs[index].mem, d->bufs[index].length, &got);
                d->bufs[index].bytesused = got;
            }
            b->index = (uint32_t)index;
            b->type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            b->memory = V4L2_MEMORY_MMAP;
            b->bytesused = (uint32_t)got;
            b->length = MAX_FRAME;
            b->flags = V4L2_BUF_FLAG_DONE;
            b->sequence = (uint32_t)(d->sequence++);
            b->timestamp.tv_sec = time(NULL);
            b->timestamp.tv_usec = 0;
            return 0;
        }
        case VIDIOC_STREAMON:
            d->streaming = 1;
            return 0;
        case VIDIOC_STREAMOFF:
            d->streaming = 0;
            return 0;
        case VIDIOC_G_CTRL:
        case VIDIOC_S_CTRL:
        case VIDIOC_G_EXT_CTRLS:
        case VIDIOC_S_EXT_CTRLS:
        case VIDIOC_S_INPUT:
        case VIDIOC_G_INPUT:
            return 0;
        default:
            return 0;
    }
}

int ioctl(int fd, unsigned long req, ...) {
    resolve_symbols();
    va_list ap; va_start(ap, req);
    void *arg = va_arg(ap, void *);
    va_end(ap);
    FakeDev *d = NULL;
    if (sim_debug() && (req & 0xff00) == 0x5600) dprintf(2, "[v4l2sim] pre-ioctl fd=%d req=0x%lx\n", fd, req);
    pthread_mutex_lock(&g_lock);
    int is_fake = fake_for_fd(fd, &d);
    if (!is_fake && (req & 0xff00) == 0x5600 && fd >= 0 && fd < MAX_FDS) {
        /* OpenCV may duplicate the camera fd internally; adopt it. */
        memset(&g_devs[fd], 0, sizeof(g_devs[fd]));
        g_devs[fd].used = 1;
        g_devs[fd].dev = 0;
        g_devs[fd].width = 3840;
        g_devs[fd].height = 3104;
        g_devs[fd].pixfmt = V4L2_PIX_FMT_MJPEG;
        d = &g_devs[fd];
        is_fake = 1;
    }
    if (is_fake) {
        if (sim_debug()) dprintf(2, "[v4l2sim] ioctl fd=%d req=0x%lx\n", fd, req);
        if (req == VIDIOC_DQBUF) {
            uint64_t now = mono_ns();
            uint64_t interval = frame_interval_ns();
            uint64_t target = d->next_frame_ns;
            if (target > now) {
                uint64_t wait_ns = target - now;
                if (wait_ns > interval) wait_ns = interval;
                pthread_mutex_unlock(&g_lock);
                struct timespec ts = { (time_t)(wait_ns / 1000000000ULL),
                                       (long)(wait_ns % 1000000000ULL) };
                nanosleep(&ts, NULL);
                pthread_mutex_lock(&g_lock);
                if (!fake_for_fd(fd, &d)) {
                    pthread_mutex_unlock(&g_lock);
                    errno = EBADF;
                    return -1;
                }
                now = mono_ns();
            }
            d->next_frame_ns = now + interval;
        }
        int ret = handle_ioctl(fd, req, arg, d);
        pthread_mutex_unlock(&g_lock);
        return ret;
    }
    pthread_mutex_unlock(&g_lock);
    return real_ioctl(fd, req, arg);
}

void *mmap(void *addr, size_t length, int prot, int flags, int fd, off_t offset) {
    resolve_symbols();
    FakeDev *d = NULL;
    pthread_mutex_lock(&g_lock);
    int is_fake = fake_for_fd(fd, &d);
    if (!is_fake) {
        pthread_mutex_unlock(&g_lock);
        return real_mmap(addr, length, prot, flags, fd, offset);
    }
    void *mem = real_mmap(NULL, length, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    int idx = (int)(offset / MAX_FRAME);
    if (mem != MAP_FAILED && idx >= 0 && idx < MAX_BUFS) {
        d->bufs[idx].mem = mem;
        d->bufs[idx].length = length;
    }
    pthread_mutex_unlock(&g_lock);
    return mem;
}

int munmap(void *addr, size_t length) {
    resolve_symbols();
    return real_munmap(addr, length);
}

int poll(struct pollfd *fds, nfds_t nfds, int timeout) {
    resolve_symbols();
    int any_fake = 0;
    for (nfds_t i = 0; i < nfds; i++) {
        FakeDev *d = NULL;
        if (fake_for_fd(fds[i].fd, &d)) {
            fds[i].revents = POLLIN | POLLRDNORM;
            any_fake = 1;
        }
    }
    if (any_fake) return 1;
    return real_poll(fds, nfds, timeout);
}

ssize_t read(int fd, void *buf, size_t count) {
    resolve_symbols();
    FakeDev *d = NULL;
    pthread_mutex_lock(&g_lock);
    int is_fake = fake_for_fd(fd, &d);
    if (!is_fake) {
        pthread_mutex_unlock(&g_lock);
        return real_read(fd, buf, count);
    }
    size_t got = 0;
    int ok = read_frame(d->dev, buf, count, &got);
    pthread_mutex_unlock(&g_lock);
    if (!ok) { errno = EAGAIN; return -1; }
    return (ssize_t)got;
}
