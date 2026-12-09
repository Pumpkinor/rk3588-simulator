/*
 * Rockchip RK3588 NPU device model
 *
 * Emulates the RK3588 NPU's register interface, regcmd parser, and INT8
 * convolution engine. Supports both the upstream Rocket DRM driver and the
 * vendor rknpu DRM driver — both program the same hardware registers via
 * MMIO, differing only in kernel-side ioctl handling and DT bindings.
 *
 * IOVA→GPA translation uses the Rockchip IOMMU v2 model (page table walk).
 * The Rocket driver additionally requires iommu.passthrough=1 on the kernel
 * command line (bypassing the IOMMU for DMA addresses).
 *
 * Execution model:
 *   1. Kernel writes PC_BASE_ADDRESS and PC_REGISTER_AMOUNTS via MMIO
 *   2. Kernel writes PC_OPERATION_ENABLE = 1
 *   3. QEMU: fetch regcmd buffer from guest memory (address_space_read)
 *   4. Parse regcmd entries into RocketConvTask
 *   5. Execute INT8 convolution in software
 *   6. Raise IRQ (lowered when guest writes PC_INTERRUPT_CLEAR)
 *
 * Multi-core: 3 independent cores, each with own MMIO + IRQ.
 * Execution is synchronous within the MMIO write handler (deterministic).
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include "qemu/osdep.h"
#include "qemu/log.h"
#include "qemu/error-report.h"
#include "qemu/timer.h"
#include "hw/misc/rockchip-npu.h"
#include "hw/misc/rockchip-iommu.h"
#include "hw/irq.h"
#include "hw/qdev-properties.h"
#include "system/address-spaces.h"
#include "migration/vmstate.h"
#include "trace.h"
#include <math.h>
#include <pthread.h>
#include <unistd.h>
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#include <immintrin.h>
#endif


/* Version that the Rocket kernel driver checks during probe */
#define ROCKET_PC_VERSION      0x00010001
#define ROCKET_PC_VERSION_NUM  0x00000001

/* Helper macros */
#define ALIGN_UP(x, a)    (((x) + (a) - 1) & ~((a) - 1))
#define DIV_ROUND_UP(n,d) (((n) + (d) - 1) / (d))
#define MIN2(a, b)        ((a) < (b) ? (a) : (b))
#define MAX2(a, b)        ((a) > (b) ? (a) : (b))

/* Activation tensor metadata cache: records the group (surface) stride of
 * every tensor a conv/reformat writes, so later convs that read the tensor
 * can use the full-tensor surface instead of the tile-local row count.
 * RKNPU templates only carry the per-tile line stride on the read side. */
typedef struct NpuTensorMeta {
    uint32_t base;
    uint32_t extent;
    uint32_t surf;
    uint8_t img;    /* float32 image (precision 3), else FP16 lanes */
} NpuTensorMeta;

#define NPU_TMAP_SIZE 8192
static NpuTensorMeta npu_tmap[NPU_TMAP_SIZE];
static int npu_tmap_next;  /* slot of the next record (wraps) */
static int npu_tmap_count; /* records held, at most NPU_TMAP_SIZE */
/* 'RKTM' in PC_VERSION marks openrknn's tensor-record pseudo task. */
#define NPU_TMAP_MAGIC 0x524b544d

static void npu_tmap_record_img(uint32_t base, uint32_t surf, uint32_t extent,
                                uint8_t img)
{
    NpuTensorMeta *e = &npu_tmap[npu_tmap_next];

    e->base = base;
    e->extent = extent;
    e->surf = surf;
    e->img = img;
    npu_tmap_next = (npu_tmap_next + 1) % NPU_TMAP_SIZE;
    if (npu_tmap_count < NPU_TMAP_SIZE)
        npu_tmap_count++;
}

static void npu_tmap_record(uint32_t base, uint32_t surf, uint32_t extent)
{
    npu_tmap_record_img(base, surf, extent, 0);
}

/* The record i places behind the newest one, NULL past the oldest.  The
 * index has to stay inside the table: with a negative one the lookups below
 * read the static data in front of it, and with a dump plan loaded those
 * entries looked like records (the ink-weight reformat of the dual-input
 * SplitNet took a 208-byte surface for its 128-byte ones and copied the
 * second half of the vector from behind the input). */
static const NpuTensorMeta *npu_tmap_entry(int i)
{
    if (i >= npu_tmap_count)
        return NULL;
    return &npu_tmap[(npu_tmap_next + NPU_TMAP_SIZE - 1 - i) % NPU_TMAP_SIZE];
}

/* Storage format of the tensor at addr: what its producer wrote (1 = a
 * float32 image), -1 when no record covers it.  The register file is not
 * enough to tell: exNorm's second Newton steps inherit RDMA_FEATURE_MODE
 * IN_PRECISION 3 from their first task while reading an FP16 tensor. */
static int npu_tmap_img(uint32_t addr)
{
    for (int i = 0;; i++) {
        const NpuTensorMeta *e = npu_tmap_entry(i);

        if (!e)
            break;
        if (addr >= e->base && addr - e->base < e->extent)
            return e->img;
    }
    return -1;
}

static bool npu_tmap_lookup(uint32_t addr, uint32_t *surf)
{
    for (int i = 0;; i++) {
        const NpuTensorMeta *e = npu_tmap_entry(i);

        if (!e)
            break;
        if (addr >= e->base && addr - e->base < e->extent) {
            *surf = e->surf;
            return true;
        }
    }
    return false;
}

/* Task ordinal inside one simulator run (each OP_ENABLE executes one task).
 * QEMU_NPU_DUMP_TASK=<n>[,<m>...] dumps those tasks' buffers. */
static int npu_task_ordinal = -1;
static int npu_dump_tasks[8];
static int npu_dump_task_count = -1;

static bool npu_want_dump_task(void)
{
    if (npu_dump_task_count < 0) {
        const char *e = getenv("QEMU_NPU_DUMP_TASK");
        npu_dump_task_count = 0;
        while (e && *e && npu_dump_task_count < 8) {
            npu_dump_tasks[npu_dump_task_count++] =
                (int)strtol(e, (char **)&e, 0);
            if (*e == ',') e++;
            else break;
        }
    }
    for (int i = 0; i < npu_dump_task_count; i++)
        if (npu_task_ordinal == npu_dump_tasks[i])
            return true;
    return false;
}

/* QEMU_NPU_DUMP_ALL=1: write every task's regcmd entries to
 * /boot/regcmd_all.txt ("<task> <idx> <target> <reg> <val>", one per line)
 * so non-conv task semantics can be studied offline. */
static int npu_dump_all_state;
static FILE *npu_regcmd_dump;

static bool npu_dump_all(void)
{
    if (!npu_dump_all_state) {
        npu_dump_all_state = getenv("QEMU_NPU_DUMP_ALL") ? 1 : -1;
        if (npu_dump_all_state > 0)
            npu_regcmd_dump = fopen("/boot/regcmd_all.txt", "w");
    }
    return npu_dump_all_state > 0 && npu_regcmd_dump != NULL;
}

/* QEMU_NPU_ACT_DUMP="t:a:l;t2:a,l" (task ordinal : guest address : length,
 * both hex or decimal) dumps guest memory regions after the listed tasks; a
 * task field "t0-t1" dumps after every task in the range.
 * QEMU_NPU_DUMP_ACT_TASK / _ADDR / _LEN is the single-region shorthand.
 * Files land in /boot as act_<task>.bin (shorthand) / act_<task>_<n>.bin. */
#define NPU_ACT_DUMP_MAX 64
typedef struct NpuActDump {
    int task;
    int task_last;
    uint32_t addr;
    uint32_t len;
    bool done;
} NpuActDump;
static NpuActDump npu_act_dumps[NPU_ACT_DUMP_MAX];
static int npu_act_dump_count = -2;
static int npu_act_task = -2;
static uint32_t npu_act_addr, npu_act_len;

static void npu_dma_read(RockchipNPUState *s, uint32_t iova,
                         void *buf, uint32_t size);

static void npu_dump_region(RockchipNPUState *s, uint32_t addr, uint32_t len,
                            const char *name)
{
    if (!len || len > (64u << 20))
        return;
    uint8_t *buf = g_malloc(len);
    npu_dma_read(s, addr, buf, len);
    char path[96];
    snprintf(path, sizeof(path), "/boot/%s", name);
    FILE *f = fopen(path, "wb");
    if (f) {
        fwrite(buf, 1, len, f);
        fclose(f);
    }
    g_free(buf);
}

/* QEMU_NPU_DUMP_PLAN=<file>: lines "task addr len [id]"; after each listed
 * task the region is written to /boot/op_<id>.bin (one line per operator
 * end, generated on the host from the guest log). Without "id" the file is
 * named after the task; an explicit id lets a region that no NPU task
 * produces (the output of an op the runtime executes on the CPU) be dumped
 * after a later task under its own name. */
#define NPU_DUMP_PLAN_MAX 1024
typedef struct NpuPlanDump {
    int task;
    uint32_t addr;
    uint32_t len;
    int id;
} NpuPlanDump;
static NpuPlanDump npu_plan_dumps[NPU_DUMP_PLAN_MAX];
static int npu_plan_count = -1;

static void npu_plan_dump(RockchipNPUState *s)
{
    if (npu_plan_count < 0) {
        const char *path = getenv("QEMU_NPU_DUMP_PLAN");
        FILE *f;

        npu_plan_count = 0;
        f = path ? fopen(path, "r") : NULL;
        if (f) {
            char line[128];

            while (npu_plan_count < NPU_DUMP_PLAN_MAX && fgets(line, sizeof(line), f)) {
                unsigned task, addr, len;
                int id = -1;

                if (sscanf(line, "%u %x %u %d", &task, &addr, &len, &id) < 3)
                    continue;
                NpuPlanDump *d = &npu_plan_dumps[npu_plan_count++];

                d->task = (int)task;
                d->addr = addr;
                d->len = len;
                d->id = id < 0 ? (int)task : id;
            }
            fclose(f);
        }
    }
    for (int i = 0; i < npu_plan_count; i++) {
        char name[48];

        if (npu_plan_dumps[i].task != npu_task_ordinal)
            continue;
        snprintf(name, sizeof(name), "op_%d.bin", npu_plan_dumps[i].id);
        npu_dump_region(s, npu_plan_dumps[i].addr, npu_plan_dumps[i].len, name);
    }
}

static void npu_maybe_dump_act(RockchipNPUState *s)
{
    if (npu_act_dump_count == -2) {
        const char *t = getenv("QEMU_NPU_DUMP_ACT_TASK");
        const char *a = getenv("QEMU_NPU_DUMP_ACT_ADDR");
        const char *l = getenv("QEMU_NPU_DUMP_ACT_LEN");
        const char *e = getenv("QEMU_NPU_ACT_DUMP");

        npu_act_task = t ? atoi(t) : -1;
        npu_act_addr = a ? (uint32_t)strtoul(a, NULL, 0) : 0;
        npu_act_len = l ? (uint32_t)strtoul(l, NULL, 0) : 0;
        npu_act_dump_count = 0;
        while (e && *e && npu_act_dump_count < NPU_ACT_DUMP_MAX) {
            char *end;
            long task = strtol(e, &end, 0);
            uint32_t addr = 0, len = 0;
            if (*end != ':' && *end != '=')
                break;
            addr = (uint32_t)strtoul(end + 1, &end, 0);
            if (*end != ':' && *end != ',' && *end != 'x')
                break;
            len = (uint32_t)strtoul(end + 1, &end, 0);
            NpuActDump *d = &npu_act_dumps[npu_act_dump_count++];
            d->task = (int)task;
            d->task_last = (int)task;
            if (*end == '-') {
                long last = strtol(end + 1, &end, 0);
                d->task_last = (int)last;
            }
            d->addr = addr;
            d->len = len;
            e = end;
            if (*e == ';' || *e == ' ')
                e++;
            else
                break;
        }
    }
    if (npu_act_task >= 0 && npu_task_ordinal == npu_act_task) {
        char name[48];
        snprintf(name, sizeof(name), "act_%d.bin", npu_task_ordinal);
        npu_dump_region(s, npu_act_addr, npu_act_len, name);
    }
    for (int i = 0; i < npu_act_dump_count; i++) {
        NpuActDump *d = &npu_act_dumps[i];
        char name[48];
        if (npu_task_ordinal < d->task || npu_task_ordinal > d->task_last)
            continue;
        if (d->done && d->task == d->task_last)
            continue;
        d->done = true;
        snprintf(name, sizeof(name), "act_%d_%d.bin", npu_task_ordinal, i);
        npu_dump_region(s, d->addr, d->len, name);
    }
    npu_plan_dump(s);
}

/* ======================================================================
 * Regcmd Parser — extract convolution parameters from packed 64-bit entries
 * ====================================================================== */

static void parse_regcmd_entry(RocketConvTask *task, uint64_t entry)
{
    uint32_t reg = (uint32_t)(entry & REGCMD_REG_MASK);
    uint32_t val = (uint32_t)((entry & REGCMD_VALUE_MASK) >> REGCMD_VALUE_SHIFT);
    uint16_t target = (uint16_t)(entry >> REGCMD_TARGET_SHIFT);

    if (target == 0x0041 || target == 0x0081) {
        /* Task trailer entries: reg 0x0008 carries the NPU sub-unit enable
         * mask (CNA/CORE/DPU/RDMA), e.g. 0x1d for a conv task. */
        if (target == 0x0081 && reg == 0x0008)
            task->enable_mask = val & 0xff;
        return;
    }
    if (entry == 0) {
        return;
    }

    switch (reg) {
    case 0x1070: task->src_addr = val; break;
    case 0x1020:
        task->has_conv = true;
        task->input_height = val & 0x7ff;
        task->input_width = (val >> 16) & 0x7ff;
        task->wrote_in_size = true;
        break;
    case 0x1024:
        task->has_conv = true;
        task->input_channels = val & 0xffff;
        task->input_channels_real = ((val >> 16) & 0x3fff) + 1;
        break;
    case 0x1028: task->has_conv = true; task->data_size2 = val & 0x7ff; break;
    case 0x102c: task->has_conv = true; task->data_size3 = val & 0x3fffff; break;
    case 0x1110: task->has_conv = true; task->weight_addr = val; break;
    case 0x1038:
        task->weight_kernels = val & 0x3fff;
        task->wrote_kernels = true;
        task->weight_height = (val >> 16) & 0x1f;
        task->weight_width = (val >> 24) & 0x1f;
        break;
    case 0x1030: task->weight_size0 = val; break;
    case 0x1034: task->weight_size1 = val; break;
    case 0x100c:
        task->has_conv = true;
        task->conv_con1 = val;
        task->depthwise = (val & 0xf) == 3;
        break;
    case 0x1014:
        task->stride_x = val & 0x7;
        task->stride_y = (val >> 3) & 0x7;
        if (task->stride_x == 0) task->stride_x = 1;
        if (task->stride_y == 0) task->stride_y = 1;
        break;
    case 0x1068:
        task->pad_top = val & 0xf;
        task->pad_left = (val >> 4) & 0xf;
        break;
    case 0x1184: task->pad_value = (int32_t)val; break;
    case 0x107c: task->input_line_stride = val & 0x0fffffff; break;
    case 0x1080: task->input_surface_stride = val & 0x0fffffff; break;
    case 0x1084: task->has_conv = true; task->fc_data_size0 = val; break;
    case 0x1088:
        task->has_conv = true;
        task->fc_data_size1 = val;
        task->wrote_fc_ds1 = true;
        break;
    case 0x3010:
        task->depthwise = task->depthwise || ((val >> 1) & 1);
        break;
    case 0x3014:
        task->output_width = (val & 0xffff) + 1;
        task->output_height = ((val >> 16) & 0xffff) + 1;
        task->wrote_out_size = true;
        break;
    case 0x3018:
        task->output_channels = (val & 0x1fff) + 1;
        task->output_channels_real = task->output_channels;
        break;
    case 0x301c: task->truncate_bits = val & 0x1f; break;
    case 0x4020: task->dst_addr = val; break;
    case 0x4024:
        task->output_surface_stride = val & 0x0fffffff;
        task->wrote_dst_surf = true;
        break;
    case 0x4030: task->dpu_cube_width = (val & 0x1fff) + 1; break;
    case 0x4034: task->dpu_cube_height = (val & 0x1fff) + 1; break;
    case 0x403c:
        task->wrote_cube_c = true;
        task->dpu_cube_channel = (val & 0x1fff) + 1;
        task->dpu_cube_channel_orig = ((val >> 16) & 0x1fff) + 1;
        task->output_channels = task->dpu_cube_channel;
        task->output_channels_real = task->dpu_cube_channel_orig;
        break;
    case 0x4040: task->bs_cfg = val; task->wrote_bs = true; break;
    case 0x4044: task->bs_alu_cfg = (int32_t)val; break;
    case 0x4048: task->bs_mul_cfg = val; break;
    case 0x404c: task->bs_relux_cmp = val; break;
    case 0x4054: task->bs_ow_op = val & 0xffff; break;
    case 0x4060: task->bn_cfg = val; task->wrote_bn = true; break;
    case 0x4064: task->bn_alu_cfg = (int32_t)val; break;
    case 0x4068: task->bn_mul_cfg = val; break;
    case 0x406c: task->bn_relux_cmp = val; break;
    case 0x4070: task->ew_cfg = val; task->wrote_ew = true; break;
    case 0x4074: task->ew_cvt_offset = (int32_t)val; break;
    case 0x4078: task->ew_cvt_scale = val; break;
    case 0x4080: task->out_cvt_offset = val; break;
    case 0x4084: task->out_cvt_scale = val & 0xffff; break;
    case 0x4088: task->out_cvt_shift = val & 0xfff; break;
    case 0x400c: task->feature_mode_cfg = val; break;
    case 0x4010: task->data_format = val; break;
    case 0x4050: task->bs_ow_cfg = val; break;
    case 0x4058:
        task->wdma_size_0 = val;
        task->wdma_channel = (val & 0x1fff) + 1;
        task->wrote_wdma = true;
        break;
    case 0x405c:
        task->wdma_size_1 = val;
        task->wdma_height = ((val >> 16) & 0x1fff) + 1;
        task->wdma_width = (val & 0x1fff) + 1;
        task->wrote_wdma = true;
        break;
    case 0x407c: task->ew_relux_cmp = val; break;
    case 0x40c0: task->surface_add = val & 0x0fffffff; break;
    case 0x5018: task->rdma_src_base_addr = val; break;
    case 0x501c: task->brdma_cfg = val; break;
    case 0x5020: task->bias_addr = val; task->wrote_bs = true; break;
    case 0x5028: task->nrdma_cfg = val; break;
    case 0x502c: task->bn_base_addr = val; break;
    case 0x5034: task->erdma_cfg = val; break;
    case 0x5038: task->ew_base_addr = val; break;
    case 0x5040:
        task->ew_surf_stride = (val >> 4) & 0x0fffffff;
        task->ew_surf_stride_bytes = val & 0x0fffffff;
        break;
    case 0x5044: task->rdma_feat_mode_cfg = val; break;
    case 0x5048: task->rdma_src_dma_cfg = val; break;
    case 0x5068: task->rdma_weight = val; break;
    case 0x500c: task->rdma_cube_width = (val & 0x1fff) + 1; break;
    case 0x5010: task->rdma_cube_height = (val & 0x1fff) + 1; break;
    case 0x5014: task->rdma_cube_channels = (val & 0x1fff) + 1; break;
    /* DPU LUT: a LUT_ACCESS_CFG write with the table-id bit set starts a
     * table stream; every following LUT_ACCESS_DATA write fills one entry
     * (access type 0 -> LE / negative half, 1 -> LO / positive half). */
    case 0x4100:
        task->lut_access_cfg = val;
        if (val) {
            task->lut_wsel = (val >> 16) & 1;
            if (task->lut_wsel)
                task->lut_lo_n = 0;
            else
                task->lut_le_n = 0;
        }
        break;
    case 0x4104:
        if (task->lut_access_cfg) {
            int sel = task->lut_wsel;
            int n = sel ? task->lut_lo_n : task->lut_le_n;
            if (n < 1024) {
                (sel ? task->lut_lo : task->lut_le)[n++] = (uint16_t)(val & 0xffff);
                if (sel)
                    task->lut_lo_n = n;
                else
                    task->lut_le_n = n;
                task->lut_loaded = true;
            }
        }
        break;
    case 0x4108: task->lut_cfg = val; break;
    case 0x410c: task->lut_info = val; break;
    case 0x4110: task->lut_le_start = val; break;
    case 0x4114: task->lut_le_end = val; break;
    case 0x4118: task->lut_lo_start = val; break;
    case 0x411c: task->lut_lo_end = val; break;
    case 0x4120: task->lut_le_slope_scale = val; break;
    case 0x4124: task->lut_le_slope_shift = val; break;
    case 0x4128: task->lut_lo_slope_scale = val; break;
    case 0x412c: task->lut_lo_slope_shift = val; break;
    case 0x600c: task->ppu_in_width = (val & 0x1fff) + 1; break;
    case 0x6010: task->ppu_in_height = (val & 0x1fff) + 1; break;
    case 0x6014: task->ppu_in_channels = (val & 0x1fff) + 1; break;
    case 0x6018: task->ppu_out_width = (val & 0x1fff) + 1; break;
    case 0x601c: task->ppu_out_height = (val & 0x1fff) + 1; break;
    case 0x6020: task->ppu_out_channels = (val & 0x1fff) + 1; break;
    case 0x6024: task->ppu_op_mode = val; break;
    case 0x6034: task->ppu_kernel_cfg = val; break;
    case 0x6040: task->ppu_pad_cfg = val; break;
    case 0x6070: task->ppu_dst_addr = val & 0xfffffff0; break;
    case 0x607c: task->ppu_dst_surf_stride = val & 0xfffffff0; break;
    case 0x6084: task->ppu_data_format = val; break;
    case 0x700c: task->ppu_src_width = (val & 0x1fff) + 1; break;
    case 0x7010: task->ppu_src_height = (val & 0x1fff) + 1; break;
    case 0x7014: task->ppu_src_channels = (val & 0x1fff) + 1; break;
    case 0x701c: task->ppu_src_addr = val; break;
    case 0x7024: task->ppu_src_line_stride = val & 0xfffffff0; break;
    case 0x7028: task->ppu_src_surf_stride = val & 0xfffffff0; break;
    case 0x0010: task->next_base_addr = val; break;
    case 0x0014: task->next_reg_amounts = val & 0xffff; break;
    default: break;
    }
}

/* Overlay one task's regcmd on the core's register file.  The file persists
 * between tasks: only the per-task state is reset, everything else keeps the
 * value left by the previous task.  The task ends at the PC_OPERATION_ENABLE
 * write (target 0x0081), which also carries the sub-unit enable mask. */
static void parse_regcmd_buffer(RocketConvTask *task, const uint64_t *entries,
                                unsigned count)
{
    task->has_conv = false;
    task->enable_mask = 0;
    task->lut_loaded = false;
    task->wrote_bs = false;
    task->wrote_ew = false;
    task->wrote_dst_surf = false;
    task->wrote_kernels = false;
    task->wrote_cube_c = false;
    task->wrote_wdma = false;
    task->wrote_bn = false;
    task->wrote_fc_ds1 = false;
    task->wrote_in_size = false;
    task->wrote_out_size = false;
    task->lut_fn = 0;
    task->next_base_addr = 0;
    task->next_reg_amounts = 0;

    for (unsigned i = 0; i < count; i++) {
        parse_regcmd_entry(task, entries[i]);
        if ((entries[i] >> REGCMD_TARGET_SHIFT) == 0x0081)
            break;
    }
}

/* ======================================================================
 * Weight unpacking — read from packed NPU weight format
 * ====================================================================== */

static int8_t read_weight(const uint8_t *weights, unsigned oc, unsigned ic,
                           unsigned kx, unsigned ky,
                           unsigned filter_w, unsigned filter_h,
                           unsigned in_channels, unsigned out_channels,
                           bool depthwise)
{
    unsigned ic_group = NPU_WEIGHT_ATOMIC_SIZE;
    if (depthwise) {
        ic_group *= 2;
    }
    unsigned oc_aligned = ALIGN_UP(MAX2(out_channels, 2), 2);
    if (depthwise) {
        oc_aligned = 1;
    }
    unsigned ic_padded = MAX2(in_channels, NPU_FEATURE_ATOMIC_SIZE);

    unsigned oc1 = oc / NPU_WEIGHT_ATOMIC_SIZE;
    unsigned oc2 = oc % NPU_WEIGHT_ATOMIC_SIZE;
    unsigned ic1 = ic / ic_group;
    unsigned ic2 = ic % ic_group;

    unsigned ic1_count = DIV_ROUND_UP(ic_padded, ic_group);
    unsigned ic2_count = MIN2(ic_padded, ic_group);
    unsigned oc2_count = MIN2(oc_aligned, NPU_WEIGHT_ATOMIC_SIZE);

    unsigned offset = oc1 * (ic1_count * filter_w * filter_h *
                             oc2_count * ic2_count);
    offset += ic1 * (filter_w * filter_h * oc2_count * ic2_count);
    offset += kx * (filter_h * oc2_count * ic2_count);
    offset += ky * (oc2_count * ic2_count);
    offset += oc2 * ic2_count;
    offset += ic2;

    return (int8_t)weights[offset];
}

/* ======================================================================
 * IOVA → GPA translation via Rockchip IOMMU page table walk
 * ====================================================================== */

static hwaddr npu_iova_to_gpa(RockchipNPUState *s, uint32_t iova)
{
    if (s->rk_iommu) {
        return rk_iommu_translate(s->rk_iommu, iova);
    }
    /* Fallback: identity mapping (iommu.passthrough=1 mode) */
    return (hwaddr)iova;
}

static void npu_dma_read(RockchipNPUState *s, uint32_t iova,
                         void *buf, uint32_t size)
{
    uint8_t *dst = buf;
    while (size > 0) {
        hwaddr gpa = npu_iova_to_gpa(s, iova);
        uint32_t page_remain = 0x1000 - (iova & 0xFFF);
        uint32_t chunk = MIN2(size, page_remain);
        address_space_read(s->dma_as, gpa, MEMTXATTRS_UNSPECIFIED,
                           dst, chunk);
        dst += chunk;
        iova += chunk;
        size -= chunk;
    }
}

/* QEMU_NPU_WATCH=lo:hi (IOVA, hex) logs every DMA write touching [lo, hi). */
static void npu_watch_write(uint32_t iova, uint32_t size)
{
    static int state;
    static uint32_t lo, hi;

    if (!state) {
        const char *e = getenv("QEMU_NPU_WATCH");

        state = -1;
        if (e && sscanf(e, "%x:%x", &lo, &hi) == 2 && hi > lo)
            state = 1;
    }
    if (state > 0 && iova < hi && iova + size > lo)
        qemu_log_mask(LOG_UNIMP,
                      "rockchip-npu: WATCH task %d write 0x%x+%u\n",
                      npu_task_ordinal, iova, size);
}

/* QEMU_NPU_DBG_TASK=lo:hi (task ordinals, hex) enables per-task debug
 * lines of the engines. */
static bool npu_dbg_task(void)
{
    static int state;
    static uint32_t lo, hi;

    if (!state) {
        const char *e = getenv("QEMU_NPU_DBG_TASK");

        state = -1;
        if (e && sscanf(e, "%x:%x", &lo, &hi) == 2 && hi >= lo)
            state = 1;
    }
    return state > 0 && npu_task_ordinal >= lo && npu_task_ordinal <= hi;
}

static void npu_dma_write(RockchipNPUState *s, uint32_t iova,
                          const void *buf, uint32_t size)
{
    const uint8_t *src = buf;

    npu_watch_write(iova, size);
    while (size > 0) {
        hwaddr gpa = npu_iova_to_gpa(s, iova);
        uint32_t page_remain = 0x1000 - (iova & 0xFFF);
        uint32_t chunk = MIN2(size, page_remain);
        address_space_write(s->dma_as, gpa, MEMTXATTRS_UNSPECIFIED,
                            src, chunk);
        src += chunk;
        iova += chunk;
        size -= chunk;
    }
}

/* ======================================================================
 * NVDLA-referenced rounding helpers
 * ====================================================================== */

static inline int32_t nvdla_truncate(int32_t value, unsigned truncate)
{
    if (truncate == 0) {
        return value;
    }
    uint32_t guide = (value >> (truncate - 1)) & 1;
    return (value >> truncate) + guide;
}

static inline int64_t nvdla_shift_right_round64(int64_t value, unsigned shift)
{
    if (shift == 0) {
        return value;
    }
    uint64_t guide = (value >> (shift - 1)) & 1;
    return (value >> shift) + guide;
}

/* ======================================================================
 * SDP X-stage pipeline (shared by BS and BN)
 * ====================================================================== */

static inline int32_t apply_sdp_x_stage(int32_t value, uint32_t cfg,
                                         int32_t alu_operand,
                                         uint32_t mul_cfg,
                                         int32_t relux_cmp)
{
    if (cfg & 0x01) {
        return value;
    }

    if (!(cfg & 0x02)) {
        uint32_t algo = (cfg >> 16) & 0xf;
        switch (algo) {
        case 0: if (value < alu_operand) value = alu_operand; break;
        case 1: if (value > alu_operand) value = alu_operand; break;
        case 2: value += alu_operand; break;
        default: break;
        }
    }

    if (!(cfg & 0x10)) {
        int16_t mul_operand = (int16_t)((mul_cfg >> 16) & 0xffff);
        unsigned mul_shift = (mul_cfg >> 8) & 0x3f;
        bool mul_prelu = (cfg >> 5) & 1;

        if (!mul_prelu || value < 0) {
            int64_t product = (int64_t)value * (int64_t)mul_operand;
            value = (int32_t)nvdla_shift_right_round64(product, mul_shift);
        }
    }

    if (!(cfg & 0x40)) {
        bool relux_en = (cfg >> 7) & 1;
        if (relux_en) {
            if (value < 0) value = 0;
            if (value > relux_cmp) value = relux_cmp;
        } else {
            if (value < 0) value = 0;
        }
    }

    return value;
}

/* ======================================================================
 * Activation LUT (DPU)
 *
 * RKNN bakes a non-linear activation into a 2 x 513-entry Q15 table that a
 * loader task streams into the DPU before the ops that use it.  Each half is
 * the activation sampled uniformly over [-xmax, 0] (LE) and [0, xmax] (LO),
 * normalised to the table's full scale.  The emulator identifies the
 * analytic function from the samples and applies it directly; the result is
 * keyed by the LUT register signature of the first task that uses it, so a
 * configuration stays known once its table has been seen.  Tasks that run
 * before any loader (the vendor runtime loads the table at init) fall back
 * to the template's activation flags.
 * ====================================================================== */

static inline float npu_half_to_float(uint16_t h);
static uint16_t npu_float_to_half(float v);

enum {
    NPU_LUT_NONE = 0, NPU_LUT_SIGMOID, NPU_LUT_SILU, NPU_LUT_TANH, NPU_LUT_MISH,
    NPU_LUT_HSWISH, NPU_LUT_HSIGMOID, NPU_LUT_GELU_ERF, NPU_LUT_GELU_TANH,
    NPU_LUT_SOFTPLUS, NPU_LUT_ELU, NPU_LUT_EXP, NPU_LUT_RELU6, NPU_LUT_RELU,
    NPU_LUT_COUNT
};

static const char *const npu_lut_names[NPU_LUT_COUNT] = {
    "none", "sigmoid", "silu", "tanh", "mish", "hswish", "hsigmoid",
    "gelu-erf", "gelu-tanh", "softplus", "elu", "exp", "relu6", "relu",
};

static double npu_lut_eval(int fn, double x)
{
    double t;

    switch (fn) {
    case NPU_LUT_SIGMOID:  return 1.0 / (1.0 + exp(-x));
    case NPU_LUT_SILU:     return x / (1.0 + exp(-x));
    case NPU_LUT_TANH:     return tanh(x);
    case NPU_LUT_MISH:     return x * tanh(x > 30.0 ? 1.0 : log(1.0 + exp(x)));
    case NPU_LUT_HSWISH:
        t = x + 3.0;
        if (t < 0.0) t = 0.0;
        if (t > 6.0) t = 6.0;
        return x * t / 6.0;
    case NPU_LUT_HSIGMOID:
        t = x + 3.0;
        if (t < 0.0) t = 0.0;
        if (t > 6.0) t = 6.0;
        return t / 6.0;
    case NPU_LUT_GELU_ERF:
        return 0.5 * x * (1.0 + erf(x * 0.7071067811865476));
    case NPU_LUT_GELU_TANH:
        return 0.5 * x * (1.0 + tanh(0.7978845608028654 *
                                     (x + 0.044715 * x * x * x)));
    case NPU_LUT_SOFTPLUS: return x > 30.0 ? x : log(1.0 + exp(x));
    case NPU_LUT_ELU:      return x > 0.0 ? x : exp(x) - 1.0;
    case NPU_LUT_EXP:      return exp(x);
    case NPU_LUT_RELU6:
        t = x < 0.0 ? 0.0 : x;
        return t > 6.0 ? 6.0 : t;
    case NPU_LUT_RELU:     return x > 0.0 ? x : 0.0;
    default:               return 0.0;
    }
}

/* Largest |F(±a*k)/c - t(±k)| over both halves, c being the least-squares
 * scale between the function and the table. */
static double npu_lut_fit(int fn, const double *tpos, const double *tneg,
                          double a, int step)
{
    double stt = 0.0, sft = 0.0, c, err = 0.0;

    for (int k = 0; k <= 512; k += step) {
        stt += tpos[k] * tpos[k] + tneg[k] * tneg[k];
        sft += npu_lut_eval(fn, a * k) * tpos[k] +
               npu_lut_eval(fn, -a * k) * tneg[k];
    }
    if (stt <= 0.0)
        return 1.0;
    c = sft / stt;
    if (c == 0.0 || !isfinite(c))
        return 1.0;
    for (int k = 0; k <= 512; k += step) {
        double e1 = fabs(npu_lut_eval(fn, a * k) / c - tpos[k]);
        double e2 = fabs(npu_lut_eval(fn, -a * k) / c - tneg[k]);
        if (e1 > err) err = e1;
        if (e2 > err) err = e2;
    }
    return err;
}

/* Fast expf accurate to <2e-6 across [-87, 88] (far tighter than FP16's 1e-3). */
static inline float npu_fast_expf(float x)
{
    if (x < -87.0f) return 0.0f;
    if (x > 88.0f) return 1.65163625e38f;
    float t = x * 1.4426950408889634f;
    int32_t k = (int32_t)(t >= 0.0f ? (t + 0.5f) : (t - 0.5f));
    float f = x - (float)k * 0.6931471805599453f;
    float p = 1.0f + f * (1.0f + f * (0.5f + f * (0.16666667f +
              f * (0.041666668f + f * 0.008333334f))));
    union { uint32_t u; float f; } s = { .u = (uint32_t)(k + 127) << 23 };
    return p * s.f;
}

static float npu_lut_eval_f(int fn, float x)
{
    float t;

    switch (fn) {
    case NPU_LUT_SIGMOID:  return 1.0f / (1.0f + npu_fast_expf(-x));
    case NPU_LUT_SILU:     return x / (1.0f + npu_fast_expf(-x));
    case NPU_LUT_TANH:     return tanhf(x);
    case NPU_LUT_MISH:     return x * tanhf(x > 30.0f ? 1.0f : logf(1.0f + npu_fast_expf(x)));
    case NPU_LUT_HSWISH:
        t = x + 3.0f;
        if (t < 0.0f) t = 0.0f;
        if (t > 6.0f) t = 6.0f;
        return x * t * (1.0f / 6.0f);
    case NPU_LUT_HSIGMOID:
        t = x + 3.0f;
        if (t < 0.0f) t = 0.0f;
        if (t > 6.0f) t = 6.0f;
        return t * (1.0f / 6.0f);
    case NPU_LUT_GELU_ERF:
        return 0.5f * x * (1.0f + erff(x * 0.70710678f));
    case NPU_LUT_GELU_TANH:
        return 0.5f * x * (1.0f + tanhf(0.79788456f *
                                        (x + 0.044715f * x * x * x)));
    case NPU_LUT_SOFTPLUS: return x > 30.0f ? x : logf(1.0f + npu_fast_expf(x));
    case NPU_LUT_ELU:      return x > 0.0f ? x : npu_fast_expf(x) - 1.0f;
    case NPU_LUT_EXP:      return npu_fast_expf(x);
    case NPU_LUT_RELU6:
        t = x < 0.0f ? 0.0f : x;
        return t > 6.0f ? 6.0f : t;
    case NPU_LUT_RELU:     return x > 0.0f ? x : 0.0f;
    default:               return 0.0f;
    }
}

static uint64_t npu_quick_hash64(const void *data, size_t len)
{
    const uint8_t *p = data;
    uint64_t h = 14695981039346656037ULL ^ (uint64_t)len;
    size_t nw = len / 8;
    size_t step = nw > 256 ? (nw / 256) : 1;

    for (size_t i = 0; i < nw; i += step) {
        uint64_t w;
        memcpy(&w, p + i * 8, 8);
        h ^= w;
        h *= 1099511628211ULL;
    }
    if (len >= 8) {
        uint64_t tail;
        memcpy(&tail, p + len - 8, 8);
        h ^= tail;
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t npu_fnv1a64(const void *data, size_t len)
{
    const uint8_t *p = data;
    uint64_t h = 14695981039346656037ULL;

    for (size_t i = 0; i < len; i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

typedef struct NpuLutIdCache {
    uint64_t hash;
    uint16_t tpos[513];
    uint16_t tneg[513];
    int fn;
    bool valid;
} NpuLutIdCache;

#define NPU_LUT_ID_CACHE_SIZE 32
static NpuLutIdCache npu_lut_id_cache[NPU_LUT_ID_CACHE_SIZE];
static int npu_lut_id_cache_next;

/* Identify which activation a loaded table encodes.  The table gives no
 * xmax, so the sampling step is searched: coarse logarithmic sweep, then a
 * golden-section refinement around the best candidate.  Results are cached by
 * exact table content so repeated loads of the same activation table are O(1). */
static int npu_lut_identify(const uint16_t *le, int nle,
                            const uint16_t *lo, int nlo)
{
    uint16_t raw_pos[513], raw_neg[513];
    double tpos[513], tneg[513];
    int best = NPU_LUT_NONE;
    double best_err = 5e-4, best_xmax = 0.0;

    if (nle < 513 || nlo < 513)
        return NPU_LUT_NONE;
    for (int k = 0; k <= 512; k++) {
        raw_pos[k] = lo[k];
        raw_neg[k] = le[nle - 1 - k];
    }
    uint64_t h = npu_fnv1a64(raw_pos, sizeof(raw_pos)) ^
                 (npu_fnv1a64(raw_neg, sizeof(raw_neg)) * 11400714819323198485ULL);
    for (int i = 0; i < NPU_LUT_ID_CACHE_SIZE; i++) {
        if (npu_lut_id_cache[i].valid && npu_lut_id_cache[i].hash == h &&
            memcmp(npu_lut_id_cache[i].tpos, raw_pos, sizeof(raw_pos)) == 0 &&
            memcmp(npu_lut_id_cache[i].tneg, raw_neg, sizeof(raw_neg)) == 0) {
            return npu_lut_id_cache[i].fn;
        }
    }
    for (int k = 0; k <= 512; k++) {
        tpos[k] = (int16_t)raw_pos[k] / 32768.0;
        tneg[k] = (int16_t)raw_neg[k] / 32768.0;
    }

    for (int fn = 1; fn < NPU_LUT_COUNT; fn++) {
        double a_best = 0.0, e_best = 1.0, lo_a, hi_a, a, e;

        for (double xm = 0.5; xm <= 128.0; xm *= 1.02) {
            a = xm / 512.0;
            e = npu_lut_fit(fn, tpos, tneg, a, 4);
            if (e < e_best) {
                e_best = e;
                a_best = a;
            }
        }
        lo_a = a_best / 1.04;
        hi_a = a_best * 1.04;
        for (int it = 0; it < 40; it++) {
            double m1 = lo_a + 0.382 * (hi_a - lo_a);
            double m2 = lo_a + 0.618 * (hi_a - lo_a);
            double e1 = npu_lut_fit(fn, tpos, tneg, m1, 1);
            double e2 = npu_lut_fit(fn, tpos, tneg, m2, 1);
            if (e1 < e2)
                hi_a = m2;
            else
                lo_a = m1;
        }
        a = 0.5 * (lo_a + hi_a);
        e = npu_lut_fit(fn, tpos, tneg, a, 1);
        if (e < best_err) {
            best_err = e;
            best = fn;
            best_xmax = 512.0 * a;
        }
    }

    {
        NpuLutIdCache *slot = &npu_lut_id_cache[npu_lut_id_cache_next];
        slot->hash = h;
        memcpy(slot->tpos, raw_pos, sizeof(raw_pos));
        memcpy(slot->tneg, raw_neg, sizeof(raw_neg));
        slot->fn = best;
        slot->valid = true;
        npu_lut_id_cache_next = (npu_lut_id_cache_next + 1) % NPU_LUT_ID_CACHE_SIZE;
    }

    qemu_log_mask(LOG_UNIMP,
                  "rockchip-npu: LUT table -> %s (xmax %.4f err %.2e)\n",
                  best ? npu_lut_names[best] : "unrecognised",
                  best_xmax, best_err);
    return best;
}

#define NPU_LUT_SIG_WORDS 11
typedef struct NpuLutEntry {
    uint32_t sig[NPU_LUT_SIG_WORDS];
    int fn;
} NpuLutEntry;
static NpuLutEntry npu_lut_entries[24];
static int npu_lut_entry_count;

static void npu_lut_signature(const RocketConvTask *t, uint32_t *sig)
{
    sig[0] = t->lut_cfg;
    sig[1] = t->lut_info;
    sig[2] = t->lut_le_start;
    sig[3] = t->lut_le_end;
    sig[4] = t->lut_lo_start;
    sig[5] = t->lut_lo_end;
    sig[6] = t->lut_le_slope_scale;
    sig[7] = t->lut_le_slope_shift;
    sig[8] = t->lut_lo_slope_scale;
    sig[9] = t->lut_lo_slope_shift;
    sig[10] = t->bn_mul_cfg;
}

static void npu_lut_register(const RocketConvTask *t, int fn)
{
    uint32_t sig[NPU_LUT_SIG_WORDS];

    if (!fn || npu_lut_entry_count >= (int)G_N_ELEMENTS(npu_lut_entries))
        return;
    npu_lut_signature(t, sig);
    for (int i = 0; i < npu_lut_entry_count; i++) {
        if (memcmp(npu_lut_entries[i].sig, sig, sizeof(sig)) == 0)
            return;
    }
    memcpy(npu_lut_entries[npu_lut_entry_count].sig, sig, sizeof(sig));
    npu_lut_entries[npu_lut_entry_count].fn = fn;
    npu_lut_entry_count++;
}

/* Activation function for a task whose DPU LUT is enabled. */
static int npu_lut_function(RocketNPUCore *core)
{
    const RocketConvTask *t = &core->rfile;
    uint32_t sig[NPU_LUT_SIG_WORDS];
    int fn = NPU_LUT_NONE;

    npu_lut_signature(t, sig);
    for (int i = 0; i < npu_lut_entry_count; i++) {
        if (memcmp(npu_lut_entries[i].sig, sig, sizeof(sig)) == 0)
            return npu_lut_entries[i].fn;
    }
    /* First user of a new LUT configuration: the tables loaded by the most
     * recent loader task belong to it. */
    if (t->lut_le_n >= 513 && t->lut_lo_n >= 513)
        fn = t->lut_table_fn;
    npu_lut_register(t, fn);
    return fn;
}

/* ======================================================================
 * Tensor bookkeeping
 *
 * Native activation layout: [group][y][x][8 channels] of 16-byte FP16 atoms,
 * groups of 8 channels ("surfaces").  A producer records the surface stride
 * of the tensor it writes; consumers that read a tiled address look the
 * stride up, since the RKNN task templates only carry line strides.
 * ====================================================================== */

static bool npu_tensor_surf(uint32_t addr, uint32_t *surf)
{
    return npu_tmap_lookup(addr, surf);
}

static float npu_load_f16(const uint8_t *p)
{
    return npu_half_to_float((uint16_t)(p[0] | (p[1] << 8)));
}

static void npu_store_f16(uint8_t *p, float v)
{
    uint16_t h = npu_float_to_half(v);
    p[0] = (uint8_t)(h & 0xff);
    p[1] = (uint8_t)(h >> 8);
}

/* FP16 lane, saturating.  The unused lanes of exNorm's scratch carry the
 * rsqrt magic of zero (about 1e19): kept finite they stay inert where the
 * norm conv's zero weights drop them; as infinities a later 0 * inf would
 * turn the used lanes into NaNs too. */
static void npu_store_f16_sat(uint8_t *p, float v)
{
    if (v > 65504.0f) {
        v = 65504.0f;
    } else if (v < -65504.0f) {
        v = -65504.0f;
    }
    npu_store_f16(p, v);
}

/* FP16 flavour of the BS/BN stage: per-channel add, optional multiply and
 * ReLU / ReLU6 clamp, following the bypass bits of the stage config. */
static float npu_sdp_stage_f(float v, uint32_t cfg, float alu,
                             uint32_t mul_cfg, float relux_cmp)
{
    if (cfg & 0x01)
        return v;

    if (!(cfg & 0x02)) {
        switch ((cfg >> 16) & 0xf) {
        case 2: v += alu; break;
        case 0: if (v < alu) v = alu; break;
        case 1: if (v > alu) v = alu; break;
        default: break;
        }
    }

    if (!(cfg & 0x10)) {
        /* FP16 models carry the multiplier as an FP16 in the register's
         * high half: the em0d mean task's BS_MUL 0x2dd80000 decodes to
         * 1/sqrt(120) (paired with BN's -1/sqrt(120) for the /N), and the
         * BN pair of a plain DW conv decodes to values ~5000 which are
         * not multipliers at all (that stage stays unused there). */
        double mul = npu_half_to_float((uint16_t)((mul_cfg >> 16) & 0xffff));
        if (!(cfg & 0x20) || v < 0.0f)
            v = (float)(v * mul);
    }

    if (!(cfg & 0x40)) {
        if (v < 0.0f)
            v = 0.0f;
        if ((cfg & 0x80) && v > relux_cmp)
            v = relux_cmp;
    }
    return v;
}

/* RKNN bf16 weight word (the exNorm variance FC): IEEE bfloat16, 0x3f80 is
 * 1.0. */
static float npu_rknn_bf16(uint16_t w)
{
    uint32_t f = (uint32_t)w << 16;
    float v;

    memcpy(&v, &f, 4);
    return v;
}

/* A BS / BN stage config that does something: ALU, MUL or ReLU not
 * bypassed.  Zero is transparent (exSoftmax13 and the Concat / Resize
 * stream carry none). */
static bool npu_stage_active(uint32_t cfg)
{
    return cfg != 0 && (!(cfg & 0x02) || !(cfg & 0x10) || !(cfg & 0x40));
}

/* Stage operands of the float DPU flavours.  The ALU operand is a 32-bit
 * register read as a float32 whatever the processing precision: exNorm's
 * Newton steps add 0x3fc00000 (1.5) from the FP16 steps as well -- read as
 * an FP16 in the high half it would be 1.9375 and the iteration diverges.
 * The multiplier is a float32 for precision 3 (exNorm variance 0x3dbb0000)
 * and an FP16 in the high half otherwise (the mean task's 0x2dd80000 is
 * 1/sqrt(120); DET's residual scales 0xbc000000 / 0x38000000 are -0.5 and
 * 0.5 only that way). */
static float npu_alu_operand(uint32_t raw)
{
    float f;

    memcpy(&f, &raw, 4);
    return f;
}

static float npu_mul_operand(uint32_t raw, uint32_t proc)
{
    if (proc == 3) {
        float f;

        memcpy(&f, &raw, 4);
        return f;
    }
    return npu_half_to_float((uint16_t)(raw >> 16));
}

/* One DPU stage of a DPU-only task: ALU, then MUL, then ReLU / ReLU6,
 * following the stage's bypass bits.  ALU_SRC selects the register or the
 * per-channel BRDMA / NRDMA operand (exNorm affine).  A multiplier of 0
 * leaves the data alone: exSDPAttention parks BS MUL "active" with a 0
 * operand across its reformat chain. */
static float npu_dpu_stage(float v, uint32_t cfg, float alu_reg,
                           float alu_dma, float mul, float relux_cmp)
{
    if (!npu_stage_active(cfg))
        return v;

    if (!(cfg & 0x02)) {
        float op = (cfg & 0x100) ? alu_dma : alu_reg;

        switch ((cfg >> 16) & 0xf) {
        case 2: v += op; break;
        case 0: if (v < op) v = op; break;
        case 1: if (v > op) v = op; break;
        default: break;
        }
    }
    if (!(cfg & 0x10) && mul != 0.0f && (!(cfg & 0x20) || v < 0.0f))
        v = v * mul;
    if (!(cfg & 0x40)) {
        if (v < 0.0f)
            v = 0.0f;
        if ((cfg & 0x80) && v > relux_cmp)
            v = relux_cmp;
    }
    return v;
}

/* INT16 stage (PROC_PRECISION 1) of a DPU-only task on one 16-bit half
 * word: MUL is (v * operand) >> (shift - 15), ALU adds the int16 operand. */
static int32_t npu_dpu_stage_i16(int32_t v, uint32_t cfg, int32_t alu,
                                 uint32_t mul_cfg)
{
    if (!npu_stage_active(cfg))
        return v;

    if (!(cfg & 0x02)) {
        switch ((cfg >> 16) & 0xf) {
        case 2: v += alu; break;
        case 0: if (v < alu) v = alu; break;
        case 1: if (v > alu) v = alu; break;
        default: break;
        }
    }
    if (!(cfg & 0x10) && (int16_t)(mul_cfg >> 16)) {
        int32_t m = (int16_t)(mul_cfg >> 16);
        int shift = (int)((mul_cfg >> 4) & 0x3f) - 15;

        v = shift >= 0 ? (v * m) >> shift : (v * m) << -shift;
    }
    if (!(cfg & 0x40) && v < 0)
        v = 0;
    return (int16_t)(uint16_t)v;
}

/* INT16 stage (PROC_PRECISION 1) of a DPU-only task over one raw 16-bit
 * lane.  exNorm's rsqrt seed (BS_MUL 0xffff0100 = operand -1, shift 16,
 * then BN_ALU 0x5f37) thus turns lane i into 0x5f37 - (i >> 1): run over
 * the two lanes of a float32 image it is the inverse square root magic on
 * the float32 bits (0x5f37 is 0x5f3759df >> 16). */
static uint16_t npu_dpu_i16_lane(uint16_t v, const RocketConvTask *task)
{
    int32_t x = (int16_t)v;

    x = npu_dpu_stage_i16(x, task->bs_cfg, (int16_t)task->bs_alu_cfg,
                          task->bs_mul_cfg);
    x = npu_dpu_stage_i16(x, task->bn_cfg, (int16_t)task->bn_alu_cfg,
                          task->bn_mul_cfg);
    return (uint16_t)x;
}

/* float32 image (precision 3): a value is the two 16-bit halves of its
 * IEEE bits in adjacent lanes. */
static float npu_load_f32img(const uint8_t *p)
{
    uint32_t bits = (uint32_t)(p[0] | (p[1] << 8)) |
                    ((uint32_t)(p[2] | (p[3] << 8)) << 16);
    float f;

    memcpy(&f, &bits, 4);
    return f;
}

static void npu_store_f32img(uint8_t *p, float v)
{
    uint32_t bits;

    memcpy(&bits, &v, 4);
    p[0] = (uint8_t)bits;
    p[1] = (uint8_t)(bits >> 8);
    p[2] = (uint8_t)(bits >> 16);
    p[3] = (uint8_t)(bits >> 24);
}

/* ======================================================================
 * FP16 Convolution Engine (RKNN board models)
 *
 * FP16 tasks use 2-byte activations/weights:
 *   - 16-byte feature atoms = 8 FP16 channels, tensors stored
 *     [group][y][x] (group = 8 channels)
 *   - weights are packed [oc1(16)][ic1(32)][ky][kx][oc2(16)][ic2]:
 *     32 input channels per block, the last block holding the remainder
 *   - bias is float32 per output channel at bias_addr (BS stage)
 *   - the model input is tightly packed NHWC FP16
 *   - DATAIN_CHANNEL is the full input channel count; DATAIN_CHANNEL_REAL
 *     only gives the channels per internal pass (in_c mod 64)
 * ====================================================================== */

static float npu_f16_lut[65536];
static bool npu_f16_lut_ready;

static float npu_half_to_float_slow(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t man = h & 0x3ff;
    uint32_t f;
    if (exp == 0) {
        if (man == 0) {
            f = sign;
        } else {
            exp = 127 - 15 + 1;
            while (!(man & 0x400)) {
                man <<= 1;
                exp--;
            }
            man &= 0x3ff;
            f = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7f800000u | (man << 13);
    } else {
        f = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    union { uint32_t u; float f; } v = { .u = f };
    return v.f;
}

static void npu_f16_lut_init(void)
{
    if (npu_f16_lut_ready) {
        return;
    }
    for (uint32_t i = 0; i < 65536; i++) {
        npu_f16_lut[i] = npu_half_to_float_slow((uint16_t)i);
    }
    npu_f16_lut_ready = true;
}

static inline float npu_half_to_float(uint16_t h)
{
    return npu_f16_lut[h];
}

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
__attribute__((target("avx2,f16c")))
static void npu_f16_to_f32_f16c(const uint16_t *src, float *dst, uint32_t n)
{
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i h = _mm_loadu_si128((const __m128i *)(src + i));
        __m256 f = _mm256_cvtph_ps(h);
        _mm256_storeu_ps(dst + i, f);
    }
    for (; i < n; i++) {
        dst[i] = npu_f16_lut[src[i]];
    }
}

static bool npu_has_f16c_avx2(void)
{
    static int has = -1;
    if (has < 0) {
        __builtin_cpu_init();
        has = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
    }
    return has;
}
#endif

static void npu_f16_to_f32_buf(const uint16_t *src, float *dst, uint32_t n)
{
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
    if (n >= 16 && npu_has_f16c_avx2()) {
        npu_f16_to_f32_f16c(src, dst, n);
        return;
    }
#endif
    for (uint32_t i = 0; i < n; i++) {
        dst[i] = npu_f16_lut[src[i]];
    }
}

static uint16_t npu_float_to_half(float v)
{
    union { uint32_t u; float f; } in = { .f = v };
    uint32_t f = in.u;
    uint16_t sign = (uint16_t)((f >> 16) & 0x8000);
    int32_t exp = (int32_t)((f >> 23) & 0xff);
    uint32_t man = f & 0x7fffff;
    if (exp == 0xff) {
        return sign | 0x7c00 | (man ? 0x200 : 0);
    }
    int32_t e = exp - 127 + 15;
    if (e >= 31) {
        return sign | 0x7c00;
    }
    if (e <= 0) {
        if (e < -10) {
            return sign;
        }
        man = (man | 0x800000) >> (1 - e);
        return sign | (uint16_t)(man >> 13);
    }
    return sign | (uint16_t)(e << 10) | (uint16_t)(man >> 13);
}

#define NPU_DMA_MAX (256u << 20)
/* MAC blocking of the FP16 convolution kernel. */
#define NPU_CONV_OC 64
#define NPU_CONV_P 8
#define NPU_CONV_TAP 64

/* Eight-lane vector used by the MAC kernel; lanes may sit at any alignment
 * and the type may alias the float accumulators it is loaded from. */
typedef float npu_v8f __attribute__((vector_size(32), aligned(4), may_alias));

/* a[k] += xv8 * w[k] over the eight lane groups of one NPU_CONV_OC row. */
#define NPU_MAC_ADD8(a, xv8, w)                  \
    (a)[0] += (xv8) * (w)[0];                    \
    (a)[1] += (xv8) * (w)[1];                    \
    (a)[2] += (xv8) * (w)[2];                    \
    (a)[3] += (xv8) * (w)[3];                    \
    (a)[4] += (xv8) * (w)[4];                    \
    (a)[5] += (xv8) * (w)[5];                    \
    (a)[6] += (xv8) * (w)[6];                    \
    (a)[7] += (xv8) * (w)[7];

/* acc[NPU_CONV_P][NPU_CONV_OC] += x[p][ic] * wf[t][ic][oc] for one block of
 * pixels and output channels.  Register-blocked 4 pixels x 16 OC (8 YMM
 * accumulators) held live across the entire (t, ic) reduction so the inner
 * loop performs zero accumulator memory loads or stores. */
#define DEF_NPU_CONV_MAC(NAME)                                                          \
static void NAME(float *acc, const float **tap, const float *wf, uint32_t ntap,          \
                 uint32_t in_c, uint32_t in_surf_f, uint32_t in_real, bool nhwc_input,   \
                 uint32_t wcols, uint32_t npx, uint32_t oc0, uint32_t noc)               \
{                                                                                       \
    for (uint32_t oc = 0; oc < noc; oc += 16) {                                         \
        const float *wbase = wf + oc0 + oc;                                             \
        uint32_t p = 0;                                                                 \
        for (; p + 4 <= npx; p += 4) {                                                  \
            npu_v8f *a0 = (npu_v8f *)(acc + (p + 0) * NPU_CONV_OC + oc);                \
            npu_v8f *a1 = (npu_v8f *)(acc + (p + 1) * NPU_CONV_OC + oc);                \
            npu_v8f *a2 = (npu_v8f *)(acc + (p + 2) * NPU_CONV_OC + oc);                \
            npu_v8f *a3 = (npu_v8f *)(acc + (p + 3) * NPU_CONV_OC + oc);                \
            npu_v8f c00 = a0[0], c01 = a0[1];                                           \
            npu_v8f c10 = a1[0], c11 = a1[1];                                           \
            npu_v8f c20 = a2[0], c21 = a2[1];                                           \
            npu_v8f c30 = a3[0], c31 = a3[1];                                           \
            for (uint32_t t = 0; t < ntap; t++) {                                       \
                const float *b0 = tap[(p + 0) * ntap + t];                              \
                const float *b1 = tap[(p + 1) * ntap + t];                              \
                const float *b2 = tap[(p + 2) * ntap + t];                              \
                const float *b3 = tap[(p + 3) * ntap + t];                              \
                const float *wt = wbase + (t * in_c) * wcols;                           \
                if (!nhwc_input && b0 && b1 && b2 && b3) {                              \
                    for (uint32_t g = 0; g < in_c; g += 8) {                            \
                        const float *p0 = b0 + (g >> 3) * in_surf_f;                    \
                        const float *p1 = b1 + (g >> 3) * in_surf_f;                    \
                        const float *p2 = b2 + (g >> 3) * in_surf_f;                    \
                        const float *p3 = b3 + (g >> 3) * in_surf_f;                    \
                        const float *wg = wt + g * wcols;                               \
                        for (uint32_t l = 0; l < 8; l++) {                              \
                            const npu_v8f *w = (const npu_v8f *)(wg + l * wcols);       \
                            npu_v8f w0 = w[0], w1 = w[1];                               \
                            float x0 = p0[l], x1 = p1[l], x2 = p2[l], x3 = p3[l];       \
                            c00 += (npu_v8f){x0, x0, x0, x0, x0, x0, x0, x0} * w0;      \
                            c01 += (npu_v8f){x0, x0, x0, x0, x0, x0, x0, x0} * w1;      \
                            c10 += (npu_v8f){x1, x1, x1, x1, x1, x1, x1, x1} * w0;      \
                            c11 += (npu_v8f){x1, x1, x1, x1, x1, x1, x1, x1} * w1;      \
                            c20 += (npu_v8f){x2, x2, x2, x2, x2, x2, x2, x2} * w0;      \
                            c21 += (npu_v8f){x2, x2, x2, x2, x2, x2, x2, x2} * w1;      \
                            c30 += (npu_v8f){x3, x3, x3, x3, x3, x3, x3, x3} * w0;      \
                            c31 += (npu_v8f){x3, x3, x3, x3, x3, x3, x3, x3} * w1;      \
                        }                                                               \
                    }                                                                   \
                } else {                                                                \
                    uint32_t ic_lim = nhwc_input ? MIN2(in_c, in_real) : in_c;          \
                    for (uint32_t ic = 0; ic < ic_lim; ic++) {                          \
                        const npu_v8f *w = (const npu_v8f *)(wt + ic * wcols);          \
                        npu_v8f w0 = w[0], w1 = w[1];                                   \
                        uint32_t off = nhwc_input ? ic : ((ic >> 3) * in_surf_f + (ic & 7));\
                        if (b0) { float x = b0[off]; if (x != 0.0f) { npu_v8f xv = (npu_v8f){x,x,x,x,x,x,x,x}; c00 += xv * w0; c01 += xv * w1; } } \
                        if (b1) { float x = b1[off]; if (x != 0.0f) { npu_v8f xv = (npu_v8f){x,x,x,x,x,x,x,x}; c10 += xv * w0; c11 += xv * w1; } } \
                        if (b2) { float x = b2[off]; if (x != 0.0f) { npu_v8f xv = (npu_v8f){x,x,x,x,x,x,x,x}; c20 += xv * w0; c21 += xv * w1; } } \
                        if (b3) { float x = b3[off]; if (x != 0.0f) { npu_v8f xv = (npu_v8f){x,x,x,x,x,x,x,x}; c30 += xv * w0; c31 += xv * w1; } } \
                    }                                                                   \
                }                                                                       \
            }                                                                           \
            a0[0] = c00; a0[1] = c01;                                                   \
            a1[0] = c10; a1[1] = c11;                                                   \
            a2[0] = c20; a2[1] = c21;                                                   \
            a3[0] = c30; a3[1] = c31;                                                   \
        }                                                                               \
        for (; p < npx; p++) {                                                          \
            npu_v8f *a0 = (npu_v8f *)(acc + p * NPU_CONV_OC + oc);                      \
            npu_v8f c00 = a0[0], c01 = a0[1];                                           \
            for (uint32_t t = 0; t < ntap; t++) {                                       \
                const float *b0 = tap[p * ntap + t];                                    \
                if (!b0) continue;                                                      \
                const float *wt = wbase + (t * in_c) * wcols;                           \
                uint32_t ic_lim = nhwc_input ? MIN2(in_c, in_real) : in_c;              \
                for (uint32_t ic = 0; ic < ic_lim; ic++) {                              \
                    float x = nhwc_input ? b0[ic] : b0[(ic >> 3) * in_surf_f + (ic & 7)];\
                    if (x == 0.0f) continue;                                            \
                    const npu_v8f *w = (const npu_v8f *)(wt + ic * wcols);              \
                    npu_v8f xv = (npu_v8f){x, x, x, x, x, x, x, x};                     \
                    c00 += xv * w[0];                                                   \
                    c01 += xv * w[1];                                                   \
                }                                                                       \
            }                                                                           \
            a0[0] = c00; a0[1] = c01;                                                   \
        }                                                                               \
    }                                                                                   \
}
DEF_NPU_CONV_MAC(npu_conv_mac_base)

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
/* FMA variant of the same kernel, selected when the host CPU has it. */
__attribute__((target("avx2,fma")))
DEF_NPU_CONV_MAC(npu_conv_mac_avx2)

static bool npu_conv_mac_has_avx2(void)
{
    static int has = -1;

    if (has < 0) {
        __builtin_cpu_init();
        has = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    }
    return has;
}
#define npu_conv_mac npu_conv_mac_dispatch
static void npu_conv_mac_dispatch(float *acc, const float **tap, const float *wf,
                                  uint32_t ntap, uint32_t in_c, uint32_t in_surf_f,
                                  uint32_t in_real, bool nhwc_input, uint32_t wcols,
                                  uint32_t npx, uint32_t oc0, uint32_t noc)
{
    if (npu_conv_mac_has_avx2())
        npu_conv_mac_avx2(acc, tap, wf, ntap, in_c, in_surf_f, in_real, nhwc_input,
                          wcols, npx, oc0, noc);
    else
        npu_conv_mac_base(acc, tap, wf, ntap, in_c, in_surf_f, in_real, nhwc_input,
                          wcols, npx, oc0, noc);
}
#else
#define npu_conv_mac npu_conv_mac_base
#endif

/* ======================================================================
 * Persistent worker pool for parallel FP16 convolutions
 * ====================================================================== */

#define NPU_MAX_WORKERS 16

typedef struct NpuConvJob {
    const RocketConvTask *task;
    const float *in_f;
    const float *wf;
    const uint16_t *wt16;
    const float *bias;
    uint8_t *out_buf;
    uint32_t in_w, in_h, in_c, in_real, in_line_f, in_surf_f;
    uint32_t out_w, out_h, write_c, kernels, out_groups, plane;
    uint32_t filt_w, filt_h, ntap, stride_x, stride_y, wcols;
    int32_t pad_left, pad_top;
    uint32_t proc;
    int lut_fn;
    bool depthwise, nhwc_input, cna_only, st_bs, st_bn, bn_relu, lut_en, swish, f32_out;
    bool split_oc; /* true: split oc0 blocks; false: split p0 blocks */
    uint32_t n_threads;
} NpuConvJob;

static pthread_mutex_t npu_pool_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t npu_pool_cv = PTHREAD_COND_INITIALIZER;
static pthread_cond_t npu_pool_done_cv = PTHREAD_COND_INITIALIZER;
static pthread_t npu_pool_threads[NPU_MAX_WORKERS];
static int npu_pool_nworkers; /* excludes calling main thread */
static bool npu_pool_ready;
static uint64_t npu_pool_gen;
static int npu_pool_pending;
static const NpuConvJob *npu_pool_job;

static void npu_store_dpu_out(uint8_t *buf, uint32_t plane, uint32_t groups,
                              uint32_t oc, float v, bool img);

static void npu_conv_run_slice(const NpuConvJob *j, uint32_t tid)
{
    const RocketConvTask *task = j->task;

    if (j->depthwise) {
        uint32_t groups = j->in_c / 8;
        uint32_t g0 = (groups * tid) / j->n_threads;
        uint32_t g1 = (groups * (tid + 1)) / j->n_threads;
        uint32_t c0 = g0 * 8;
        uint32_t c1 = MIN2(g1 * 8, j->in_c);
        for (uint32_t oy = 0; oy < j->out_h; oy++) {
            for (uint32_t ox = 0; ox < j->out_w; ox++) {
                uint8_t *op = j->out_buf + ((oy * j->out_w + ox) * 8) * 2;
                for (uint32_t c = c0; c < c1; c++) {
                    const float *gp = j->in_f + (c >> 3) * j->in_surf_f;
                    float v = j->bias[c];
                    uint32_t sb = c & ~31u;
                    uint32_t bc = MIN2(32, j->in_c - sb);
                    const uint16_t *wc = j->wt16 + sb * j->ntap;

                    for (uint32_t ky = 0; ky < j->filt_h; ky++) {
                        int32_t iy = (int32_t)(oy * j->stride_y) + (int32_t)ky - j->pad_top;
                        if (iy < 0 || iy >= (int32_t)j->in_h)
                            continue;
                        for (uint32_t kx = 0; kx < j->filt_w; kx++) {
                            int32_t ix = (int32_t)(ox * j->stride_x) + (int32_t)kx - j->pad_left;
                            if (ix < 0 || ix >= (int32_t)j->in_w)
                                continue;
                            v += npu_half_to_float(wc[(ky * j->filt_w + kx) * bc + (c & 31)]) *
                                 gp[(uint32_t)iy * j->in_line_f + (uint32_t)ix * 8 + (c & 7)];
                        }
                    }
                    if (!(task->bs_cfg & 0x01))
                        v = npu_sdp_stage_f(v, task->bs_cfg, 0.0f, task->bs_mul_cfg,
                                            (float)(int32_t)task->bs_relux_cmp);
                    if (j->bn_relu)
                        v = npu_sdp_stage_f(v, task->bn_cfg, 0.0f, task->bn_mul_cfg,
                                            (float)(int32_t)task->bn_relux_cmp);
                    if (j->lut_fn)
                        v = npu_lut_eval_f(j->lut_fn, v);
                    else if (j->lut_en && j->swish)
                        v = v / (1.0f + expf(-v));
                    npu_store_dpu_out(op, j->plane, j->out_groups, c, v, j->f32_out);
                }
            }
        }
        return;
    }

    float acc[NPU_CONV_P][NPU_CONV_OC] __attribute__((aligned(64)));
    const float *tapstk[NPU_CONV_P * NPU_CONV_TAP];
    const float **tap = j->ntap <= NPU_CONV_TAP
                        ? tapstk : g_new0(const float *, NPU_CONV_P * j->ntap);
    uint32_t npix = j->out_h * j->out_w;
    uint32_t oc_start = 0, oc_end = j->write_c;
    uint32_t p_start = 0, p_end = npix;

    if (j->split_oc) {
        uint32_t nblk = DIV_ROUND_UP(j->write_c, NPU_CONV_OC);
        uint32_t b0 = (nblk * tid) / j->n_threads;
        uint32_t b1 = (nblk * (tid + 1)) / j->n_threads;
        oc_start = b0 * NPU_CONV_OC;
        oc_end = MIN2(b1 * NPU_CONV_OC, j->write_c);
    } else {
        uint32_t nblk = DIV_ROUND_UP(npix, NPU_CONV_P);
        uint32_t b0 = (nblk * tid) / j->n_threads;
        uint32_t b1 = (nblk * (tid + 1)) / j->n_threads;
        p_start = b0 * NPU_CONV_P;
        p_end = MIN2(b1 * NPU_CONV_P, npix);
    }

    for (uint32_t oc0 = oc_start; oc0 < oc_end; oc0 += NPU_CONV_OC) {
        uint32_t noc = MIN2(NPU_CONV_OC, oc_end - oc0);

        for (uint32_t p0 = p_start; p0 < p_end; p0 += NPU_CONV_P) {
            uint32_t npx = MIN2(NPU_CONV_P, p_end - p0);

            for (uint32_t p = 0; p < npx; p++) {
                uint32_t oy = (p0 + p) / j->out_w;
                uint32_t ox = (p0 + p) % j->out_w;

                memcpy(acc[p], j->bias + oc0, noc * sizeof(float));
                for (uint32_t t = noc; t < NPU_CONV_OC; t++)
                    acc[p][t] = 0.0f;
                for (uint32_t t = 0; t < j->ntap; t++) {
                    int32_t iy = (int32_t)(oy * j->stride_y) + (int32_t)(t / j->filt_w) -
                                 j->pad_top;
                    int32_t ix = (int32_t)(ox * j->stride_x) + (int32_t)(t % j->filt_w) -
                                 j->pad_left;

                    tap[p * j->ntap + t] = (iy >= 0 && iy < (int32_t)j->in_h &&
                                            ix >= 0 && ix < (int32_t)j->in_w)
                                           ? (j->nhwc_input
                                              ? j->in_f + ((uint32_t)iy * j->in_w +
                                                           (uint32_t)ix) * j->in_real
                                              : j->in_f + (uint32_t)iy * j->in_line_f +
                                                (uint32_t)ix * 8)
                                           : NULL;
                }
            }
            npu_conv_mac(acc[0], tap, j->wf, j->ntap, j->in_c, j->in_surf_f, j->in_real,
                         j->nhwc_input, j->wcols, npx, oc0, noc);
            for (uint32_t p = 0; p < npx; p++) {
                uint8_t *op = j->out_buf + ((p0 + p) * 8) * 2;

                for (uint32_t k = 0; k < noc; k++) {
                    uint32_t oc = oc0 + k;
                    float v = acc[p][k];

                    if (oc >= j->kernels)
                        v = 0.0f;
                    else if (j->cna_only) {
                        if (j->st_bs)
                            v = npu_dpu_stage(v, task->bs_cfg,
                                              npu_alu_operand(task->bs_alu_cfg),
                                              0.0f,
                                              npu_mul_operand(task->bs_mul_cfg, j->proc),
                                              (float)(int32_t)task->bs_relux_cmp);
                        if (j->st_bn)
                            v = npu_dpu_stage(v, task->bn_cfg,
                                              npu_alu_operand(task->bn_alu_cfg),
                                              0.0f,
                                              npu_mul_operand(task->bn_mul_cfg, j->proc),
                                              (float)(int32_t)task->bn_relux_cmp);
                    } else if (!(task->bs_cfg & 0x01))
                        v = npu_sdp_stage_f(v, task->bs_cfg, 0.0f,
                                            task->bs_mul_cfg,
                                            (float)(int32_t)task->bs_relux_cmp);
                    if (oc < j->kernels && !j->cna_only && j->bn_relu)
                        v = npu_sdp_stage_f(v, task->bn_cfg, 0.0f,
                                            task->bn_mul_cfg,
                                            (float)(int32_t)task->bn_relux_cmp);
                    if (j->lut_fn)
                        v = npu_lut_eval_f(j->lut_fn, v);
                    else if (j->lut_en && j->swish)
                        v = v / (1.0f + expf(-v));
                    npu_store_dpu_out(op, j->plane, j->out_groups, oc, v, j->f32_out);
                }
            }
        }
    }
    if (tap != tapstk)
        g_free(tap);
}

static void *npu_pool_worker(void *arg)
{
    uint32_t tid = (uint32_t)(uintptr_t)arg;
    uint64_t seen = 0;

    for (;;) {
        const NpuConvJob *job;
        pthread_mutex_lock(&npu_pool_mu);
        while (npu_pool_gen == seen) {
            pthread_cond_wait(&npu_pool_cv, &npu_pool_mu);
        }
        seen = npu_pool_gen;
        job = npu_pool_job;
        pthread_mutex_unlock(&npu_pool_mu);

        if (tid < job->n_threads) {
            npu_conv_run_slice(job, tid);
        }

        pthread_mutex_lock(&npu_pool_mu);
        if (--npu_pool_pending == 0) {
            pthread_cond_signal(&npu_pool_done_cv);
        }
        pthread_mutex_unlock(&npu_pool_mu);
    }
    return NULL;
}

static uint32_t npu_pool_max_threads(void)
{
    if (!npu_pool_ready) {
        long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        int want = (ncpu > 1) ? (int)(ncpu / 2) : 1;
        const char *env = getenv("QEMU_NPU_THREADS");
        if (env && *env) {
            want = atoi(env);
        }
        if (want < 1) want = 1;
        if (want > NPU_MAX_WORKERS) want = NPU_MAX_WORKERS;
        if (want > 12 && !(env && *env)) want = 12;
        npu_pool_nworkers = want - 1;
        for (int i = 0; i < npu_pool_nworkers; i++) {
            pthread_create(&npu_pool_threads[i], NULL, npu_pool_worker,
                           (void *)(uintptr_t)(i + 1));
            pthread_detach(npu_pool_threads[i]);
        }
        npu_pool_ready = true;
    }
    return (uint32_t)(npu_pool_nworkers + 1);
}

static void npu_conv_dispatch(NpuConvJob *job, uint32_t n_threads)
{
    if (n_threads <= 1) {
        job->n_threads = 1;
        npu_conv_run_slice(job, 0);
        return;
    }
    job->n_threads = n_threads;
    pthread_mutex_lock(&npu_pool_mu);
    npu_pool_job = job;
    npu_pool_pending = npu_pool_nworkers;
    npu_pool_gen++;
    pthread_cond_broadcast(&npu_pool_cv);
    pthread_mutex_unlock(&npu_pool_mu);

    npu_conv_run_slice(job, 0);

    pthread_mutex_lock(&npu_pool_mu);
    while (npu_pool_pending > 0) {
        pthread_cond_wait(&npu_pool_done_cv, &npu_pool_mu);
    }
    pthread_mutex_unlock(&npu_pool_mu);
}

/* Output element of a conv task's DPU stage: an FP16 lane or -- float32
 * processing with DPU OUT_PRECISION 3 -- the two 16-bit halves of the
 * float32 bits in the lane pair behind the channel (channel c of a
 * float32 image lives in lanes 2c, 2c+1). */
static void npu_store_dpu_out(uint8_t *buf, uint32_t plane, uint32_t groups,
                              uint32_t oc, float v, bool img)
{
    uint32_t lane = img ? 2 * oc : oc;
    uint8_t *p = buf + (lane >> 3) * plane + (lane & 7) * 2;

    if (!img) {
        npu_store_f16(p, v);
    } else if ((lane >> 3) < groups) {
        npu_store_f32img(p, v);
    }
}

static void execute_convolution_fp16(RockchipNPUState *s, RocketNPUCore *core)
{
    RocketConvTask *task = &core->rfile;
    /* CNA-only task (em=0x0d): the DPU applies the stages this task
     * programmed itself, operand by operand (exNorm mean / variance).  A
     * regular conv keeps the bias / ReLU handling of the MAC loop. */
    bool cna_only = (task->enable_mask & 0xff) == 0x0d;
    uint32_t out_w = task->output_width;
    uint32_t out_h = task->output_height;
    uint32_t out_c = ALIGN_UP(task->output_channels ? task->output_channels : 8, 8);
    /* The real (unpadded) channel count lives in the DPU data-cube channel
     * register (0x403c, FC tasks encode padded/real there): written this
     * task, or persisting through a compact task chain (RKNN only emits
     * registers that change).  A task that wrote its own kernel count
     * (WT_SIZE2) keeps out_c, so a stale 0x403c cannot truncate a normal
     * convolution. */
    uint32_t out_real = (task->dpu_cube_channel_orig &&
                         task->dpu_cube_channel_orig <= out_c &&
                         (task->wrote_cube_c || !task->wrote_kernels)) ?
                        task->dpu_cube_channel_orig : out_c;
    uint32_t in_w = task->input_width;
    uint32_t in_h = task->input_height;
    /* The CNA-only FC of a compact chain restates its input channel count
     * in CNA_FC_DATA_SIZE1 only (exNorm variance: 120, while DATA_SIZE1
     * still carries the broadcast conv's 8).  Kept off the register file:
     * the norm conv behind it reads those 8 again. */
    uint32_t in_ch = task->input_channels;
    if (cna_only && task->wrote_fc_ds1 && (task->fc_data_size1 & 0xffff))
        in_ch = task->fc_data_size1 & 0xffff;
    uint32_t in_c = ALIGN_UP(MAX2(in_ch, 8), 8);
    uint32_t in_real = task->input_channels_real;
    uint32_t filt_w = task->weight_width ? task->weight_width : 1;
    uint32_t filt_h = task->weight_height ? task->weight_height : 1;
    uint32_t kernels = task->weight_kernels ? MIN2(task->weight_kernels, out_c) : out_c;
    /* Depthwise tasks (CLS global average pooling, CON1 mode 3) convolve
     * per channel pair; WT_KERNELS only counts 1 there. */
    bool depthwise = (task->conv_con1 & 0xf) == 3;
    /* CON1 bit 15 without bit 13 is the FC reduce-max used by exSoftmax:
     * every output channel takes the largest input lane of the pixel (the
     * stored one-hot kernels are placeholders).  Regular convolutions carry
     * both bits — except a first-layer conv with no LUT activation (the
     * SplitNet board model's 3x3 ConvRelu reads the packed input with bit 15
     * alone): a real spatial kernel is never a reduce-max. */
    bool fc_max = (task->conv_con1 & 0xa000) == 0x8000 &&
                  filt_w <= 1 && filt_h <= 1;
    /* BN stage as a pure activation (ALU and MUL bypassed, RELUX on): the
     * ReLU of conv tasks that have no LUT (toolkit 2.2.0 models, BN_CFG
     * 0x12).  LUT-activated tasks also leave bit 0 clear (0x20040) but run
     * an ALU with a flag operand, so only the exact bypass pattern fires. */
    bool bn_relu = (task->bn_cfg & 0x53) == 0x12;
    /* CNA-only stages: only configs the task wrote itself count (exNorm's
     * norm conv inherits "add 1.5" from the Newton step before it). */
    uint32_t proc = task->data_format & 7;
    bool st_bs = cna_only && task->wrote_bs && npu_stage_active(task->bs_cfg);
    bool st_bn = cna_only && task->wrote_bn && npu_stage_active(task->bn_cfg);
    /* CON1 PROC_PRECISION 3 (the CNA runs the exNorm variance FC in 32
     * bit): the weights are RKNN bf16 words.  The LUT-activated convs also
     * carry IN_PRECISION 3 but FP16 weights. */
    bool wt_bf16 = ((task->conv_con1 >> 7) & 7) == 3;
    /* float32 processing (PROC_PRECISION 3) with OUT_PRECISION 3 writes a
     * float32 image: value = the two 16-bit halves of its IEEE bits in
     * adjacent lanes (the exNorm variance, whose rsqrt seed does int16
     * maths on the halves).  An FP16 task carries OUT_PRECISION 3 without
     * any storage effect (exNorm's squares are FP16: the scratch is sized
     * for one 16-bit lane per value). */
    bool f32_out = proc == 3 && ((task->data_format >> 29) & 7) == 3;

    /* A compact FC task may re-point the weights and restate the output
     * channel count without rewriting WT_SIZE2 (CLS exSoftmax sum
     * broadcast raises it; the DFL's 1-kernel rows cap it — a stale
     * WT_SIZE2 would read past the 16-value weight blob): the real
     * channel count then gives the kernel count. */
    if (!task->wrote_kernels && task->dpu_cube_channel_orig &&
        task->dpu_cube_channel_orig <= out_c)
        kernels = task->dpu_cube_channel_orig;

    if (depthwise)
        kernels = in_c;
    uint32_t stride_x = task->stride_x ? task->stride_x : 1;
    uint32_t stride_y = task->stride_y ? task->stride_y : 1;
    int32_t pad_left = (int32_t)task->pad_left;
    int32_t pad_top = (int32_t)task->pad_top;
    /* A CNA-only FC task of a compact chain may restate only its addresses
     * and the WDMA sizes (the board YOLOv8s DFL projection: four batches,
     * each a 212-row task followed by four 2047-row ones; the first of the
     * four inherits the 212 of the row task before it).  The rows the task
     * really computes are the ones its own WDMA writes; the inherited CNA /
     * DPU data sizes belong to the previous task. */
    if (cna_only && task->wrote_wdma && !task->wrote_in_size &&
        !task->wrote_out_size &&
        (task->wdma_width != out_w || task->wdma_height != out_h)) {
        out_w = task->wdma_width;
        out_h = task->wdma_height;
        if (filt_w == 1 && filt_h == 1 && stride_x == 1 && stride_y == 1) {
            in_w = out_w;
            in_h = out_h;
        }
    }
    /* Only the model input is packed NHWC (DATAIN_CHANNEL_REAL < 8 with
     * an 8-channel cube and a real CON2 surface stride).  FC-mode cubes
     * (exSoftmax, Gemm) are native with padded lanes: CON2 is 0 or an FC
     * marker near 2^28 there (0x0ffffffd; exNorm's broadcast convs carry
     * 0x0fffff88 over an 8-lane atom whose lane 0 is the mean) -- a real
     * surface never reaches 16 MB. */
    bool nhwc_input = (in_ch == 8 && in_real > 0 && in_real < 8 &&
                       task->input_surface_stride != 0 &&
                       task->input_surface_stride < 0x01000000);
    bool lut_en = task->lut_cfg != 0 && !(task->ew_cfg & 0x80);
    int lut_fn = lut_en ? task->lut_fn : NPU_LUT_NONE;
    /* Fallback for LUT tasks whose table could not be identified. */
    bool swish = (task->conv_con1 & 0x2000) ||
                 ((task->feature_mode_cfg & 0x18) == 0);

    if (out_w == 0 || out_h == 0 || in_w == 0 || in_h == 0 ||
        !task->weight_addr)
        return;

    /* Only the channel groups the tensor actually owns are written (a
     * 1-row DFL conv: out_c pads to 16 but the tensor holds one group, the
     * second group's range belongs to the next tensor).  Compute loops must
     * span exactly this write extent, never out_c. */
    uint32_t out_groups = MAX2(DIV_ROUND_UP(out_real, 8),
                               DIV_ROUND_UP(kernels, 8));
    if (f32_out)
        out_groups = MAX2(out_groups, DIV_ROUND_UP(2 * kernels, 8));
    uint32_t write_c = out_groups * 8;
    uint32_t in_groups = in_c / 8;
    uint32_t in_line = in_w * 16;
    uint32_t in_surf = 0;
    uint32_t in_bytes;

    if (!nhwc_input) {
        /* An FC task (1x1 input) reads one contiguous channel row: every
         * channel group is a single atom, whatever older tensor records
         * claim for the address (row k of a re-tiled [N, C, 1, 1] FC cube
         * lies inside the storage of tensors that lived there before). */
        if (in_w == 1 && in_h == 1) {
            in_surf = in_line;
        } else if (!npu_tensor_surf(task->src_addr, &in_surf) ||
                   in_surf < in_h * in_line) {
            in_surf = in_h * in_line;
        }
        in_bytes = (in_groups - 1) * in_surf + in_h * in_line;
    } else {
        in_bytes = in_w * in_h * in_real * 2;
    }
    if (in_bytes == 0 || in_bytes > NPU_DMA_MAX)
        return;

    /* Weight atoms: [oc1][ic1(32)][ky][kx][oc2][ic2].  A last input-channel
     * block of at most 16 channels is stored compact; otherwise it is padded
     * to the full 32 (WT_SIZE1 carries the real per-kernel size, e.g. 24 and
     * 120 input channels are stored as 32 and 128). */
    uint32_t nb = (in_c + 31) / 32;
    uint32_t icp = in_c;
    uint32_t icp_reg = task->weight_size1 && !(task->weight_size1 % (2 * filt_h * filt_w))
                           ? task->weight_size1 / (2 * filt_h * filt_w) : 0;
    if (icp_reg >= in_c && icp_reg <= nb * 32) {
        icp = icp_reg;
    } else if (in_c % 32 > 16) {
        icp = nb * 32;
    }
    uint32_t wt_elems = 0;
    if (depthwise) {
        wt_elems = filt_h * filt_w * in_c;
    }
    for (uint32_t b = 0; !depthwise && b < (kernels + 15) / 16; b++) {
        uint32_t oc2c = MIN2(16, kernels - 16 * b);
        for (uint32_t bb = 0; bb < nb; bb++)
            wt_elems += filt_h * filt_w * oc2c * (bb + 1 < nb ? 32 : icp - 32 * bb);
    }
    if (wt_elems == 0 || wt_elems * 2 > NPU_DMA_MAX)
        return;

    uint8_t *in_raw = g_malloc(in_bytes);
    npu_dma_read(s, task->src_addr, in_raw, in_bytes);

    uint8_t *wt_raw = g_malloc(wt_elems * 2);
    npu_dma_read(s, task->weight_addr, wt_raw, wt_elems * 2);

    /* Bias: float32 per channel, added by the BS stage when it is active. */
    bool use_bias = task->wrote_bs && !(task->bs_cfg & 0x03) &&
                    task->bias_addr && ((task->bs_cfg >> 16) & 0xf) == 2;
    float *bias = g_malloc0(out_c * sizeof(float));
    if (use_bias)
        npu_dma_read(s, task->bias_addr, bias, kernels * sizeof(float));

    /* Convert activations once (keep the source layout, widen halves). */
    float *in_f = g_malloc((in_bytes / 2) * sizeof(float));
    const uint16_t *in_h16 = (const uint16_t *)in_raw;
    npu_f16_to_f32_buf(in_h16, in_f, in_bytes / 2);
    uint32_t in_line_f = in_line / 2;
    uint32_t in_surf_f = in_surf / 2;

    /* Repack weights as [tap][ic][oc] with rows padded to NPU_CONV_OC so the
     * MAC inner loop has a constant trip count.  Entries are keyed by content
     * (sampled hash + exact byte comparison), not DMA address: the app's REC
     * pool maps identical weights into three core-specific BOs, and all of
     * them can share one repacked copy.  LRU retention across models avoids
     * throwing REC's working set away whenever DET/OBB runs. */
    uint32_t wcols = ALIGN_UP(out_c, NPU_CONV_OC);
    uint32_t ntap = filt_h * filt_w;
    uint32_t wsize = ntap * in_c * wcols;
    typedef struct NpuWtCacheEntry {
        uint32_t elems, wsize, in_c, nb;
        bool bf16;
        uint64_t hash;
        uint64_t last_use;
        uint8_t *raw;
        float *wf;
    } NpuWtCacheEntry;
    enum { NPU_WT_CACHE_SLOTS = 256 };
    static NpuWtCacheEntry wt_cache[NPU_WT_CACHE_SLOTS];
    static uint64_t wt_cache_clock;
    static size_t wt_cache_bytes;
    float *wf = NULL;
    const uint16_t *wt16 = (const uint16_t *)wt_raw;

    if (!depthwise) {
        uint64_t wh = npu_quick_hash64(wt_raw, wt_elems * 2);
        for (int ci = 0; ci < NPU_WT_CACHE_SLOTS; ci++) {
            NpuWtCacheEntry *ce = &wt_cache[ci];
            if (ce->wf && ce->elems == wt_elems && ce->wsize == wsize &&
                ce->in_c == in_c && ce->nb == nb && ce->bf16 == wt_bf16 &&
                ce->hash == wh &&
                memcmp(ce->raw, wt_raw, wt_elems * 2) == 0) {
                wf = ce->wf;
                ce->last_use = ++wt_cache_clock;
                break;
            }
        }
        if (!wf) {
            uint32_t wsrc = 0;
            size_t need_bytes = (size_t)wsize * sizeof(float) + wt_elems * 2;
            while (wt_cache_bytes + need_bytes > (256u << 20)) {
                int oldest = -1;
                for (int ci = 0; ci < NPU_WT_CACHE_SLOTS; ci++) {
                    NpuWtCacheEntry *ce = &wt_cache[ci];
                    if (ce->wf && (oldest < 0 ||
                                   ce->last_use < wt_cache[oldest].last_use))
                        oldest = ci;
                }
                if (oldest < 0) break;
                NpuWtCacheEntry *ce = &wt_cache[oldest];
                wt_cache_bytes -= (size_t)ce->wsize * sizeof(float) + ce->elems * 2;
                g_free(ce->wf);
                g_free(ce->raw);
                memset(ce, 0, sizeof(*ce));
            }
            int victim = -1, oldest = -1;
            for (int ci = 0; ci < NPU_WT_CACHE_SLOTS; ci++) {
                if (!wt_cache[ci].wf) {
                    victim = ci;
                    break;
                }
                if (oldest < 0 || wt_cache[ci].last_use < wt_cache[oldest].last_use)
                    oldest = ci;
            }
            if (victim < 0) victim = oldest;
            if (victim < 0) victim = 0;
            NpuWtCacheEntry *slot = &wt_cache[victim];
            if (slot->wf) {
                wt_cache_bytes -= (size_t)slot->wsize * sizeof(float) + slot->elems * 2;
                g_free(slot->wf);
                g_free(slot->raw);
                memset(slot, 0, sizeof(*slot));
            }
            slot->wf = g_new0(float, wsize);
            wf = slot->wf;
            for (uint32_t b = 0; b < (kernels + 15) / 16; b++) {
                uint32_t oc2c = MIN2(16, kernels - 16 * b);
                for (uint32_t bb = 0; bb < nb; bb++) {
                    uint32_t bw = bb + 1 < nb ? 32 : icp - 32 * bb;
                    for (uint32_t ky = 0; ky < filt_h; ky++) {
                        for (uint32_t kx = 0; kx < filt_w; kx++) {
                            uint32_t t = ky * filt_w + kx;
                            for (uint32_t oc2 = 0; oc2 < oc2c; oc2++) {
                                float *wdst = wf + (t * in_c) * wcols + 16 * b + oc2;
                                for (uint32_t i2 = 0; i2 < bw; i2++) {
                                    /* padded lanes carry no input channel */
                                    float wv = wt_bf16 ? npu_rknn_bf16(wt16[wsrc])
                                                       : npu_half_to_float(wt16[wsrc]);
                                    wsrc++;
                                    if (32 * bb + i2 < in_c)
                                        wdst[(32 * bb + i2) * wcols] = wv;
                                }
                            }
                        }
                    }
                }
            }
            slot->raw = g_memdup2(wt_raw, wt_elems * 2);
            slot->elems = wt_elems;
            slot->wsize = wsize;
            slot->in_c = in_c;
            slot->nb = nb;
            slot->bf16 = wt_bf16;
            slot->hash = wh;
            slot->last_use = ++wt_cache_clock;
            wt_cache_bytes += need_bytes;
        }
    }

    uint32_t plane = out_h * out_w * 16;
    uint8_t *out_buf = g_malloc0(out_groups * plane);

    if (fc_max) {
        for (uint32_t oy = 0; oy < out_h; oy++) {
            for (uint32_t ox = 0; ox < out_w; ox++) {
                const float *fp = in_f + (uint32_t)oy * in_line_f + (uint32_t)ox * 8;
                float mx = 0.0f;

                for (uint32_t c = 0; c < in_c; c++) {
                    float iv = fp[(c >> 3) * in_surf_f + (c & 7)];

                    if (c == 0 || iv > mx)
                        mx = iv;
                }
                uint8_t *op = out_buf + ((oy * out_w + ox) * 8) * 2;
                for (uint32_t oc = 0; oc < write_c; oc++)
                    npu_store_dpu_out(op, plane, out_groups, oc, mx, f32_out);
            }
        }
    } else {
        uint32_t npix = out_h * out_w;
        uint32_t max_t = npu_pool_max_threads();
        uint32_t n_threads = 1;
        bool split_oc = false;

        if (depthwise) {
            uint64_t work = (uint64_t)npix * ntap * in_c;
            uint32_t groups = in_c / 8;
            if (max_t > 1 && work >= (1ULL << 18) && groups >= 2) {
                n_threads = MIN2(max_t, groups);
            }
        } else {
            uint64_t work = (uint64_t)npix * ntap * in_c * write_c;
            if (max_t > 1 && work >= (1ULL << 18)) {
                uint32_t oc_blks = DIV_ROUND_UP(write_c, NPU_CONV_OC);
                uint32_t p_blks = DIV_ROUND_UP(npix, NPU_CONV_P);
                if (oc_blks >= 2) {
                    split_oc = true;
                    n_threads = MIN2(max_t, oc_blks);
                } else if (p_blks >= 8) {
                    split_oc = false;
                    n_threads = MIN2(max_t, p_blks / 4);
                }
            }
        }

        NpuConvJob job = {
            .task = task,
            .in_f = in_f,
            .wf = wf,
            .wt16 = wt16,
            .bias = bias,
            .out_buf = out_buf,
            .in_w = in_w, .in_h = in_h, .in_c = in_c, .in_real = in_real,
            .in_line_f = in_line_f, .in_surf_f = in_surf_f,
            .out_w = out_w, .out_h = out_h, .write_c = write_c,
            .kernels = kernels, .out_groups = out_groups, .plane = plane,
            .filt_w = filt_w, .filt_h = filt_h, .ntap = ntap,
            .stride_x = stride_x, .stride_y = stride_y, .wcols = wcols,
            .pad_left = pad_left, .pad_top = pad_top,
            .proc = proc, .lut_fn = lut_fn,
            .depthwise = depthwise, .nhwc_input = nhwc_input,
            .cna_only = cna_only, .st_bs = st_bs, .st_bn = st_bn,
            .bn_relu = bn_relu, .lut_en = lut_en, .swish = swish,
            .f32_out = f32_out, .split_oc = split_oc,
            .n_threads = n_threads,
        };
        npu_conv_dispatch(&job, n_threads);
    }

    /* Output: every channel group is its own [y][x] plane; the surface
     * stride is the full tensor's (tiles only cover part of the height). */
    uint32_t out_surf = 0;
    /* DST_SURF_STRIDE lives in the persistent register file: a compact task
     * that does not rewrite it keeps the surface stride of the task before
     * it (RKNN omits unchanged registers). */
    if (task->output_surface_stride >= plane)
        out_surf = task->output_surface_stride;
    else if (!npu_tensor_surf(task->dst_addr, &out_surf) || out_surf < plane)
        out_surf = plane;

    /* Channel-split conv blocks.  The runtime patches DST with
     * tensor_offset + template val, where the template val of a split
     * continuation is either the block's compact slot (tensor base +
     * accumulated extent of the earlier blocks — the CLS global-average
     * pool's 384+384+384+128 blocks land exactly there) or a strided
     * working-allocation slot exactly TWO fill-lengths past the tensor
     * base (PP-LCNet's DW halves; the vendor compacts those with a
     * trailing REFORMAT that our runtime patches wrongly, so QEMU folds
     * them itself).  Fold ONLY the exact strided address: the compact
     * case must pass through untouched, and unrelated convs (row tiles,
     * exNorm staging tensors at anchor+0x500) match neither address. */
    {
        uint32_t extent = out_groups * out_surf;
        int32_t wt_d = (int32_t)(task->weight_addr - core->chain_wt);
        /* A continuation block reads the input channel block right behind
         * the anchor's (groups * surface, the full rows -- DET-back tiles
         * its halves): exNorm's broadcast conv follows the mean FC with the
         * same 1x40 / 1x1 geometry but reads the mean -- the anchor's own
         * output -- and lands two fill-lengths past it. */
        bool cont = task->input_width == core->chain_in_w &&
                    task->input_height == core->chain_in_h &&
                    task->weight_width == core->chain_kw &&
                    task->weight_height == core->chain_kh &&
                    task->src_addr == core->chain_src0 + core->chain_src_ext &&
                    wt_d > 0 && wt_d <= 0x100000;
        if (!core->chain_active || task->dst_addr == core->chain_dst0) {
            /* Anchor the chain tensor: at the first conv of a run (the
             * dispatcher clears chain_active on every non-conv task), or
             * when the tensor base is rewritten (a later op reusing the
             * slot — the four SE convs share one tensor address). */
            core->chain_src0 = task->src_addr;
            core->chain_src_ext = in_groups * in_surf;
            core->chain_dst0 = task->dst_addr;
            core->chain_wt = task->weight_addr;
            core->chain_fill = extent;
            core->chain_in_w = task->input_width;
            core->chain_in_h = task->input_height;
            core->chain_kw = task->weight_width;
            core->chain_kh = task->weight_height;
            core->chain_fold_raw = 0;
            core->chain_fold_ext = 0;
        } else if (core->chain_fold_raw &&
                   task->dst_addr >= core->chain_fold_raw &&
                   task->dst_addr < core->chain_fold_raw + core->chain_fold_ext) {
            /* Row tile of a folded channel-split block: DET-back's DW
             * halves are H-tiled (80 rows as a 70-row task plus 11-row
             * tiles), and a tile of the SECOND block carries the strided
             * base + its intra-plane offset.  It must land in the folded
             * block at the same offset.  Address-range gated (the strided
             * staging area belongs to this op alone), no geometry check —
             * a row tile's H differs from the anchor's. */
            uint32_t raw = task->dst_addr;
            task->dst_addr += core->chain_fold_to - core->chain_fold_raw;
            qemu_log_mask(LOG_UNIMP,
                          "rockchip-npu: ch-split tile dst 0x%x -> 0x%x "
                          "(fold 0x%x -> 0x%x)\n", raw, task->dst_addr,
                          core->chain_fold_raw, core->chain_fold_to);
        } else if (cont) {
            uint32_t expected = core->chain_dst0 + core->chain_fill;
            uint32_t strided = core->chain_dst0 + 2 * core->chain_fill;
            if (task->dst_addr == strided) {
                qemu_log_mask(LOG_UNIMP,
                              "rockchip-npu: ch-split block dst 0x%x -> 0x%x "
                              "(anchor 0x%x fill 0x%x)\n",
                              task->dst_addr, expected, core->chain_dst0,
                              core->chain_fill);
                task->dst_addr = expected;
                core->chain_fold_raw = strided;
                core->chain_fold_to = expected;
                core->chain_fold_ext = extent;
                core->chain_fill += extent;
            } else if (task->dst_addr == expected) {
                /* already the compact slot */
                core->chain_fill += extent;
            }
            /* anything else writes some other tensor: leave it, and keep
             * the chain anchored (row tiles of the anchor block pass
             * through here — their dst is inside the tensor already) */
        }
    }
    /* Fused element-wise stage of an em=0x1d conv task (ConvAdd, exNorm
     * affine): the DPU part combines the conv's own output with the
     * tensor at RDMA_EW.  Gated on the task writing EW_CFG itself — a
     * stale INSEL from the previous task must not fire. */
    if (task->wrote_ew && ((task->ew_cfg >> 22) & 3) &&
        !(task->ew_cfg & 0x02) && task->ew_base_addr &&
        (uint64_t)out_groups * plane <= NPU_DMA_MAX) {
        uint32_t algo = (task->ew_cfg >> 16) & 0xf;
        /* EW_OP_TYPE (bit 2) selects the multiply whatever the ALU nibble
         * says: the PP-LCNet SE gate (0x008003c4) and the exNorm norm conv
         * (0x108003c4) both carry it with a zero nibble. */
        if (task->ew_cfg & 0x4)
            algo = 5;
        else if (algo == 0)
            algo = 0xf0; /* sentinel: skip the fused stage */
        if (algo != 0xf0) {
        uint32_t eb_surf = task->ew_surf_stride_bytes;
        bool eb_cast = false;
        if (eb_surf < plane) {
            uint32_t tm = 0;
            bool found = npu_tensor_surf(task->ew_base_addr, &tm);
            if (found && tm == 16 && plane > 16) {
                eb_surf = 16;
                eb_cast = true;
            } else if (!found || tm < plane) {
                eb_surf = plane;
            } else {
                eb_surf = tm;
            }
        }
        uint32_t bstep = eb_cast ? 16 : plane;
        uint8_t *b_buf = g_malloc0(out_groups * bstep);
        for (uint32_t g = 0; g < out_groups; g++)
            npu_dma_read(s, task->ew_base_addr + g * eb_surf,
                         b_buf + g * bstep, bstep);
        for (uint32_t g = 0; g < out_groups; g++) {
            uint8_t *ap = out_buf + g * plane;
            const uint8_t *bp = b_buf + g * bstep;
            for (uint32_t i = 0; i < plane; i += 2) {
                float x = npu_load_f16(ap + i);
                float y = npu_load_f16(eb_cast ? bp + (i % 16) : bp + i);
                float r;
                switch (algo) {
                case 0: r = MAX2(x, y); break;
                case 1: r = MIN2(x, y); break;
                case 2: r = x + y; break;
                case 3: r = y != 0.0f ? x / y : 0.0f; break;
                case 4: r = x - y; break;
                default: r = x * y; break;
                }
                npu_store_f16(ap + i, r);
            }
        }
        g_free(b_buf);
        qemu_log_mask(LOG_UNIMP,
                      "rockchip-npu: fused EW algo=%u %ux%ux%u conv=0x%x "
                      "b=0x%x dst=0x%x\n", algo, out_w, out_h, out_c,
                      task->dst_addr, task->ew_base_addr, task->dst_addr);
        }
    }
    for (uint32_t g = 0; g < out_groups; g++)
        npu_dma_write(s, task->dst_addr + g * out_surf, out_buf + g * plane, plane);
    npu_tmap_record_img(task->dst_addr, out_surf,
                        (out_groups - 1) * out_surf + plane, f32_out);
    core->chain_active = true;
    qemu_log_mask(LOG_UNIMP,
                  "rockchip-npu: FP16 conv %ux%ux%u -> %ux%ux%u(%u) "
                  "k=%ux%u s=%ux%u nhwc=%d lut=%s wt=0x%x src=0x%x dst=0x%x "
                  "isurf=0x%x osurf=0x%x real=%u\n",
                  in_w, in_h, task->input_channels, out_w, out_h, out_c,
                  kernels, filt_w, filt_h, stride_x, stride_y, nhwc_input,
                  lut_fn ? npu_lut_names[lut_fn] : "-", task->weight_addr,
                  task->src_addr, task->dst_addr, in_surf, out_surf, out_real);

    g_free(in_raw);
    g_free(wt_raw);
    g_free(bias);
    g_free(in_f);
    g_free(out_buf);
}

/* ======================================================================
 * DPU-only tasks (em=0x18): copies (Concat/Split/Reshape staging), the EW
 * binary ops (Add/...), RDMA unpooling (Resize) and the standalone LUT ops.
 * All of them move [group][y][x] FP16 atom planes.
 * ====================================================================== */

static void execute_dpu_task(RockchipNPUState *s, RocketNPUCore *core)
{
    RocketConvTask *task = &core->rfile;
    uint32_t src = task->rdma_src_base_addr;
    uint32_t dst = task->dst_addr;
    uint32_t proc = task->data_format & 7;
    uint32_t in_w = task->rdma_cube_width;
    uint32_t in_h = task->rdma_cube_height;
    uint32_t in_c = task->rdma_cube_channels;
    uint32_t plane, groups, in_surf, out_surf;
    uint8_t *buf;

    /* RDMA unpooling: nearest-neighbour upsample.  DPU_DST_SURF_STRIDE is
     * the output line stride here and SURFACE_ADD the output surface. */
    if (task->rdma_src_dma_cfg & 0x1000 && in_w && in_h && in_c) {
        uint32_t kw = (task->rdma_src_dma_cfg & 7) + 1;
        uint32_t kh = ((task->rdma_src_dma_cfg >> 3) & 7) + 1;
        uint32_t sw = ((task->rdma_src_dma_cfg >> 6) & 7) + 1;
        uint32_t sh = ((task->rdma_src_dma_cfg >> 9) & 7) + 1;
        uint32_t ow = in_w * sw, oh = in_h * sh;
        uint32_t in_line = in_w * 16;
        uint32_t out_line = ow * 16;
        uint32_t out_plane = oh * out_line;

        groups = DIV_ROUND_UP(in_c, 8);
        if (!npu_tensor_surf(src, &in_surf) || in_surf < in_h * in_line)
            in_surf = in_h * in_line;
        if (src == 0 || dst == 0 ||
            (groups - 1) * in_surf + in_h * in_line > NPU_DMA_MAX)
            return;
        out_surf = task->surface_add ? task->surface_add : out_plane;
        buf = g_malloc0(groups * out_plane);
        uint8_t *inb = g_malloc0((groups - 1) * in_surf + in_h * in_line);
        npu_dma_read(s, src, inb, (groups - 1) * in_surf + in_h * in_line);
        for (uint32_t g = 0; g < groups; g++) {
            const uint8_t *ip = inb + g * in_surf;
            uint8_t *op = buf + g * out_plane;
            for (uint32_t iy = 0; iy < in_h; iy++) {
                for (uint32_t ix = 0; ix < in_w; ix++) {
                    const uint8_t *ia = ip + iy * in_line + ix * 16;
                    for (uint32_t dy = 0; dy < kh; dy++) {
                        uint32_t oy = iy * sh + dy;
                        if (oy >= oh)
                            continue;
                        for (uint32_t dx = 0; dx < kw; dx++) {
                            uint32_t ox = ix * sw + dx;
                            if (ox < ow)
                                memcpy(op + oy * out_line + ox * 16, ia, 16);
                        }
                    }
                }
            }
            npu_dma_write(s, dst + g * out_surf, op, out_plane);
        }
        npu_tmap_record(dst, out_surf, (groups - 1) * out_surf + out_plane);
        qemu_log_mask(LOG_UNIMP,
                      "rockchip-npu: unpool %ux%ux%u -> %ux%ux%u k=%ux%u "
                      "src=0x%x dst=0x%x oline=0x%x osurf=0x%x\n",
                      in_w, in_h, in_c, ow, oh, in_c, kw, kh, src, dst,
                      out_line, out_surf);
        g_free(inb);
        g_free(buf);
        return;
    }

    /* BS / BN stages the task programmed itself and that do something
     * (exNorm's Newton steps, rsqrt seed and affine).  Inherited configs are
     * not the task's own: exSDPAttention leaves "MUL by 0" armed across its
     * reformat chain. */
    bool x1 = task->wrote_bs && npu_stage_active(task->bs_cfg);
    bool x2 = task->wrote_bn && npu_stage_active(task->bn_cfg);
    bool stages = (proc == 0 || proc == 2 || proc == 3) && (x1 || x2);
    bool i16_stages = proc == 1 && (x1 || x2);
    bool lut_on = task->lut_cfg && !(task->ew_cfg & 0x80) && task->lut_fn;
    /* EW binary op: dst = RDMA src <op> EW (second operand): a configured
     * op that is not bypassed and an operand address.  ERDMA bit 0 disables
     * the port -- but only for a task that did not program the EW op itself:
     * the register file persists, and exNorm's first Newton step (the only
     * task of its step writing EW_CFG and EW_BASE) inherits the bit from the
     * INT16 rsqrt seed before it.  Without that multiply the step is no
     * Newton iteration (it converges to 1/v, not 1/sqrt(v)).  The Concat /
     * Resize stream writes no EW_CFG at all. */
    bool ew_on = task->ew_cfg != 0 && !(task->ew_cfg & 0x03) &&
                 task->ew_base_addr &&
                 (!(task->erdma_cfg & 0x01) || task->wrote_ew);
    if (npu_dbg_task()) {
        qemu_log_mask(LOG_UNIMP,
                      "rockchip-npu: dpu dbg task %d proc=%u bs=%08x/%d bn=%08x/%d "
                      "ew=%08x ewb=%x erd=%08x x1=%d x2=%d ew_on=%d lut=%d fmode=%x\n",
                      npu_task_ordinal, proc, task->bs_cfg, task->wrote_bs,
                      task->bn_cfg, task->wrote_bn, task->ew_cfg,
                      task->ew_base_addr, task->erdma_cfg, x1, x2, ew_on,
                      lut_on, task->feature_mode_cfg);
    }

    /* "Transpose-reshape" staging (PROC_PRECISION 1): a chain of reformat
     * tasks whose net effect is a byte copy of the tensor. */
    if ((proc == 1 || (task->feature_mode_cfg & 0x40000000)) && !i16_stages) {
        uint32_t atoms = DIV_ROUND_UP(in_c, 8) * in_w * in_h;
        uint32_t watoms = DIV_ROUND_UP(task->wdma_channel, 8) *
                          task->wdma_width * task->wdma_height;
        atoms = MAX2(atoms, watoms);
        if (atoms == 0 || atoms * 16 > NPU_DMA_MAX || !src || !dst)
            return;
        if (src == dst) {
            qemu_log_mask(LOG_UNIMP,
                          "rockchip-npu: TP reformat in place at 0x%x skipped\n",
                          dst);
            return;
        }
        buf = g_malloc(atoms * 16);
        npu_dma_read(s, src, buf, atoms * 16);
        npu_dma_write(s, dst, buf, atoms * 16);
        npu_tmap_record_img(dst, atoms * 16, atoms * 16,
                            npu_tmap_img(src) == 1);
        qemu_log_mask(LOG_UNIMP,
                      "rockchip-npu: TP reformat copy %u atoms 0x%x -> 0x%x\n",
                      atoms, src, dst);
        g_free(buf);
        return;
    }

    /* Element-wise pipeline: BS stage, BN stage, EW binary op (exNorm's
     * squares, Newton steps and affine; the residual / softmax binary ops).
     * EW op codes (verified against ONNX: OBB residual ADD, CLS exSoftmax
     * SUB + DIV): 0 MAX, 1 MIN, 2 ADD, 3 DIV, 4 SUB, 5 MUL. */
    if (ew_on || i16_stages || (stages && !lut_on)) {
        uint32_t w = task->dpu_cube_width, h = task->dpu_cube_height;
        uint32_t c = task->dpu_cube_channel;
        uint32_t algo = (task->ew_cfg >> 16) & 0xf;
        uint32_t b_surf;
        /* EW_OP_TYPE (bit 2) selects the multiply whatever the ALU nibble
         * says: the PP-LCNet SE gate (0x008003c4) and exNorm (0x108003c4,
         * 0x100003c4) carry it with a zero nibble. */
        if (task->ew_cfg & 0x4)
            algo = 5;

        if (!w || !h || !c)
            return;
        groups = DIV_ROUND_UP(c, 8);
        plane = w * h * 16;
        if (!npu_tensor_surf(src, &in_surf) || in_surf < plane)
            in_surf = plane;
        b_surf = task->ew_surf_stride_bytes;
        /* PP-LCNet SE gate: the B tensor is [1,C,1,1] — one atom per
         * channel group — and must be broadcast across A's pixels. The
         * tmap carries the real 16-byte group stride; the generic fallback
         * below would clobber it with A's plane stride and read past the
         * gate tensor. */
        bool b_cast = false;
        if (ew_on && b_surf < plane) {
            uint32_t tm = 0;
            bool found = npu_tensor_surf(task->ew_base_addr, &tm);
            if (found && tm == 16 && plane > 16) {
                b_surf = 16;
                b_cast = true;
            } else if (!found || tm < plane) {
                b_surf = plane;
            } else {
                b_surf = tm;
            }
        }
        out_surf = (task->output_surface_stride >= plane) ?
                   task->output_surface_stride : plane;
        if (groups * plane > NPU_DMA_MAX)
            return;

        /* Per-channel stage operands from BRDMA / NRDMA: FP16 multipliers
         * (exNorm gamma), float32 ALU data (beta). */
        uint16_t *mul_dma = NULL;
        float *alu_dma = NULL;
        bool x1_mul_dma = x1 && !(task->bs_cfg & 0x10) && (task->bs_mul_cfg & 1);
        bool x1_alu_dma = x1 && !(task->bs_cfg & 0x02) && (task->bs_cfg & 0x100);
        bool x2_mul_dma = x2 && !(task->bn_cfg & 0x10) && (task->bn_mul_cfg & 1);
        bool x2_alu_dma = x2 && !(task->bn_cfg & 0x02) && (task->bn_cfg & 0x100);
        if (!task->bias_addr)
            x1_mul_dma = x1_alu_dma = false;
        if (!task->bn_base_addr)
            x2_mul_dma = x2_alu_dma = false;
        if (x1_mul_dma || x2_mul_dma)
            mul_dma = g_malloc0(c * 2);
        if (x1_alu_dma || x2_alu_dma)
            alu_dma = g_malloc0(c * 4);
        if (x1_mul_dma)
            npu_dma_read(s, task->bias_addr, mul_dma, c * 2);
        if (x2_mul_dma)
            npu_dma_read(s, task->bn_base_addr, mul_dma, c * 2);
        if (x1_alu_dma)
            npu_dma_read(s, task->bias_addr, alu_dma, c * 4);
        if (x2_alu_dma)
            npu_dma_read(s, task->bn_base_addr, alu_dma, c * 4);
        /* Data formats of the three streams.  Precision 3 is a float32
         * image (a value = its IEEE bits over two adjacent lanes) and
         * float32 processing, four elements per atom.  A and the EW operand
         * have the format their producers wrote (tensor map; the registers
         * -- RDMA_FEATURE_MODE_CFG and DPU_DATA_FORMAT IN_PRECISION -- only
         * decide tensors without a record), the output is an image when
         * float32 processing writes OUT_PRECISION 3.  exNorm: variance
         * (float32 FC, image) -> INT16 rsqrt seed on the halves (image) ->
         * Newton step 1 in float32 over both images with FP16 output ->
         * steps 2 and 3 in FP16, their first task still reading the
         * variance image; the FP16 steps take the whole 32-bit ALU operand
         * as float32 (1.5). */
        bool f32p = proc == 3;
        int src_img = npu_tmap_img(src);
        int ew_img = ew_on ? npu_tmap_img(task->ew_base_addr) : -1;
        bool img_a = src_img >= 0 ? src_img == 1
                                : ((task->rdma_feat_mode_cfg >> 15) & 7) == 3;
        bool img_b = ew_img >= 0 ? ew_img == 1
                                 : ((task->data_format >> 26) & 7) == 3;
        bool img_o = f32p && ((task->data_format >> 29) & 7) == 3;
        uint32_t n = f32p ? 4 : 8;             /* elements per A atom */

        /* Per-channel stage operands from BRDMA / NRDMA: FP16 multipliers
         * (exNorm gamma), float32 ALU data (beta). */
        float x1_alu = npu_alu_operand(task->bs_alu_cfg);
        float x1_mul = npu_mul_operand(task->bs_mul_cfg, proc);
        float x2_alu = npu_alu_operand(task->bn_alu_cfg);
        float x2_mul = npu_mul_operand(task->bn_mul_cfg, proc);
        uint8_t *a = g_malloc0(groups * plane);
        uint8_t *b = ew_on ? g_malloc0(groups * plane) : NULL;
        for (uint32_t g = 0; g < groups; g++) {
            npu_dma_read(s, src + g * in_surf, a + g * plane, plane);
            if (!ew_on)
                continue;
            /* b_cast: one gate atom per group, parked compactly so the
             * loop's b + g * 16 indexing matches. */
            if (b_cast)
                npu_dma_read(s, task->ew_base_addr + g * b_surf, b + g * 16, 16);
            else
                npu_dma_read(s, task->ew_base_addr + g * b_surf, b + g * plane, plane);
        }
        if (algo > 5) {
            static bool warned;
            if (!warned) {
                warned = true;
                qemu_log_mask(LOG_UNIMP,
                              "rockchip-npu: EW algo %u not modelled, using ADD\n",
                              algo);
            }
        }
        uint8_t *o = a;
        if (i16_stages) {
            for (uint32_t i = 0; i < groups * plane; i += 2) {
                uint16_t v = npu_dpu_i16_lane((uint16_t)(a[i] | (a[i + 1] << 8)),
                                              task);

                a[i] = (uint8_t)v;
                a[i + 1] = (uint8_t)(v >> 8);
            }
        } else {
            o = g_malloc0(groups * plane);
            for (uint32_t g = 0; g < groups; g++) {
                for (uint32_t pix = 0; pix < plane; pix += 16) {
                    const uint8_t *aa = a + g * plane + pix;
                    const uint8_t *ba = b_cast ? b + g * 16 : b + g * plane + pix;
                    uint8_t *oa = o + g * plane + pix;

                    for (uint32_t k = 0; k < n; k++) {
                        /* first A lane of the element -- a lane pair for
                         * float32 processing, the lane itself otherwise --
                         * and the lane pair it reads an image from */
                        uint32_t al = f32p ? 2 * k : k;
                        uint32_t pl = al & ~1u;
                        float r = img_a ? npu_load_f32img(aa + pl * 2)
                                        : npu_load_f16(aa + al * 2);
                        float a0 = r;
                        float y = 0.0f;

                        if (stages) {
                            uint32_t ch = g * 8 + al;

                            if (x1)
                                r = npu_dpu_stage(r, task->bs_cfg, x1_alu,
                                                  x1_alu_dma ? alu_dma[ch] : 0.0f,
                                                  x1_mul_dma ? npu_half_to_float(mul_dma[ch])
                                                             : x1_mul,
                                                  (float)(int32_t)task->bs_relux_cmp);
                            if (x2)
                                r = npu_dpu_stage(r, task->bn_cfg, x2_alu,
                                                  x2_alu_dma ? alu_dma[ch] : 0.0f,
                                                  x2_mul_dma ? npu_half_to_float(mul_dma[ch])
                                                             : x2_mul,
                                                  (float)(int32_t)task->bn_relux_cmp);
                        }
                        if (ew_on) {
                            y = img_b ? npu_load_f32img(ba + pl * 2)
                                      : npu_load_f16(ba + al * 2);

                            switch (algo) {
                            case 0: r = MAX2(r, y); break;
                            case 1: r = MIN2(r, y); break;
                            case 2: r = r + y; break;
                            case 3: r = y != 0.0f ? r / y : 0.0f; break;
                            case 4: r = r - y; break;
                            default: r = r * y; break;
                            }
                        }
                        if (npu_dbg_task() && g == 0 && pix == 0 && k == 0)
                            qemu_log_mask(LOG_UNIMP,
                                          "rockchip-npu: dpu dbg task %d elem0 "
                                          "a=%.7g b=%.7g r=%.7g imgs=%d%d%d\n",
                                          npu_task_ordinal, a0, y, r, img_a, img_b,
                                          img_o);
                        if (img_o) {
                            npu_store_f32img(oa + 4 * k, r);
                        } else if (f32p) {
                            /* both lanes of the pair carry the FP16 value */
                            npu_store_f16_sat(oa + 4 * k, r);
                            npu_store_f16_sat(oa + 4 * k + 2, r);
                        } else {
                            npu_store_f16_sat(oa + 2 * k, r);
                        }
                    }
                }
            }
        }
        for (uint32_t g = 0; g < groups; g++)
            npu_dma_write(s, dst + g * out_surf, o + g * plane, plane);
        /* the INT16 stages rework an image lane by lane: it stays one */
        npu_tmap_record_img(dst, out_surf, (groups - 1) * out_surf + plane,
                            img_o || (i16_stages && img_a));
        qemu_log_mask(LOG_UNIMP,
                      "rockchip-npu: EW algo=%u %ux%ux%u a=0x%x b=0x%x "
                      "dst=0x%x%s%s%s\n", ew_on ? algo : 0xff, w, h, c, src,
                      task->ew_base_addr, dst, x1 ? " bs" : "",
                      x2 ? " bn" : "", i16_stages ? " i16" : "");
        if (o != a)
            g_free(o);
        g_free(mul_dma);
        g_free(alu_dma);
        g_free(b);
        g_free(a);
        return;
    }

    /* Standalone LUT activation (e.g. Sigmoid). */
    if (task->lut_cfg && !(task->ew_cfg & 0x80) && task->lut_fn) {
        if (!in_w || !in_h)
            return;
        groups = DIV_ROUND_UP(in_c, 8);
        plane = in_w * in_h * 16;
        if (!npu_tensor_surf(src, &in_surf) || in_surf < plane)
            in_surf = plane;
        out_surf = (task->output_surface_stride >= plane) ?
                   task->output_surface_stride : plane;
        if (groups * plane > NPU_DMA_MAX)
            return;
        buf = g_malloc0(groups * plane);
        for (uint32_t g = 0; g < groups; g++)
            npu_dma_read(s, src + g * in_surf, buf + g * plane, plane);
        for (uint32_t i = 0; i < groups * plane; i += 2) {
            float v = npu_load_f16(buf + i);
            v = (float)npu_lut_eval(task->lut_fn, v);
            npu_store_f16(buf + i, v);
        }
        for (uint32_t g = 0; g < groups; g++)
            npu_dma_write(s, dst + g * out_surf, buf + g * plane, plane);
        npu_tmap_record(dst, out_surf, (groups - 1) * out_surf + plane);
        qemu_log_mask(LOG_UNIMP,
                      "rockchip-npu: LUT %s %ux%ux%u src=0x%x dst=0x%x\n",
                      npu_lut_names[task->lut_fn], in_w, in_h, in_c, src, dst);
        g_free(buf);
        return;
    }

    /* Plain copy (Concat / Split / staging).  Compact tasks restate only the
     * WDMA size registers and inherit the RDMA/DPU cube geometry from the
     * previous task (e.g. Split's second output: 0x500c still carries the
     * first output's tail width).  When this task wrote the WDMA sizes, that
     * geometry is the authoritative copy shape. */
    if (task->wrote_wdma && task->wdma_width && task->wdma_height &&
        task->wdma_channel) {
        in_w = task->wdma_width;
        in_h = task->wdma_height;
        in_c = task->wdma_channel;
    }
    if (!in_w || !in_h || !in_c) {
        in_w = task->wdma_width;
        in_h = task->wdma_height;
        in_c = task->wdma_channel;
    }
    if (!in_w || !in_h || !in_c) {
        in_w = task->dpu_cube_width;
        in_h = task->dpu_cube_height;
        in_c = task->dpu_cube_channel;
    }
    if (!in_w || !in_h || !in_c || !src || !dst)
        return;

    /* Trailing REFORMAT of a conv op: copies the conv's input over the
     * tensor the tiles just wrote. */
    if (core->chain_active && dst == core->chain_dst0 &&
        src == core->chain_src0) {
        qemu_log_mask(LOG_UNIMP,
                      "rockchip-npu: trailing REFORMAT skipped (conv output "
                      "0x%x, src 0x%x)\n", dst, src);
        return;
    }
    if (src == dst)
        return;

    groups = DIV_ROUND_UP(in_c, 8);
    plane = in_w * in_h * 16;
    if (!npu_tensor_surf(src, &in_surf) || in_surf < plane)
        in_surf = plane;
    out_surf = (task->output_surface_stride >= plane) ?
               task->output_surface_stride : plane;
    if ((groups - 1) * in_surf + plane > NPU_DMA_MAX)
        return;

    buf = g_malloc(plane);
    for (uint32_t g = 0; g < groups; g++) {
        npu_dma_read(s, src + g * in_surf, buf, plane);
        npu_dma_write(s, dst + g * out_surf, buf, plane);
    }
    npu_tmap_record(dst, out_surf, (groups - 1) * out_surf + plane);
    qemu_log_mask(LOG_UNIMP,
                  "rockchip-npu: copy %ux%ux%u src=0x%x dst=0x%x plane=0x%x "
                  "isurf=0x%x osurf=0x%x\n",
                  in_w, in_h, in_c, src, dst, plane, in_surf, out_surf);
    g_free(buf);
}

/* ======================================================================
 * PPU pooling (em=0x60)
 *
 * The pooling engine reads a [channel][y][x] window per channel group
 * (RDMA line/surface strides) and writes the pooled window with the output
 * surface stride; the output line stride follows from the two.
 * ====================================================================== */

static void execute_ppu_task(RockchipNPUState *s, RocketNPUCore *core)
{
    RocketConvTask *task = &core->rfile;
    uint32_t in_w = task->ppu_in_width, in_h = task->ppu_in_height;
    uint32_t out_w = task->ppu_out_width, out_h = task->ppu_out_height;
    uint32_t kw = (task->ppu_kernel_cfg & 0xf) + 1;
    uint32_t kh = ((task->ppu_kernel_cfg >> 8) & 0xf) + 1;
    uint32_t sw = ((task->ppu_kernel_cfg >> 16) & 0xf) + 1;
    uint32_t sh = ((task->ppu_kernel_cfg >> 20) & 0xf) + 1;
    uint32_t pad_left = task->ppu_pad_cfg & 7;
    uint32_t pad_top = (task->ppu_pad_cfg >> 4) & 7;
    uint32_t method = task->ppu_op_mode & 3;
    uint32_t src = task->ppu_src_addr, dst = task->ppu_dst_addr;
    uint32_t src_line = task->ppu_src_line_stride ?
                        task->ppu_src_line_stride : in_w * 16;
    uint32_t src_surf = task->ppu_src_surf_stride ?
                        task->ppu_src_surf_stride : in_h * src_line;
    uint32_t dst_surf = task->ppu_dst_surf_stride ?
                        task->ppu_dst_surf_stride : out_h * out_w * 16;
    uint32_t groups = DIV_ROUND_UP(task->ppu_in_channels, 8);
    uint32_t out_line = (out_h && dst_surf % out_h == 0 &&
                         dst_surf / out_h >= out_w * 16) ?
                        dst_surf / out_h : out_w * 16;
    uint32_t in_plane = in_h * src_line;
    uint32_t out_plane = out_h * out_w * 16;
    uint32_t out_extent = (groups - 1) * dst_surf + out_h * out_line;

    if (!in_w || !in_h || !out_w || !out_h || !src || !dst ||
        groups * in_plane > NPU_DMA_MAX || out_extent > NPU_DMA_MAX)
        return;

    uint8_t *inb = g_malloc0(groups * in_plane);
    uint8_t *outb = g_malloc0(groups * out_plane);
    for (uint32_t g = 0; g < groups; g++)
        npu_dma_read(s, src + g * src_surf, inb + g * in_plane,
                     MIN2(in_plane, src_surf));

    for (uint32_t g = 0; g < groups; g++) {
        const uint8_t *ip = inb + g * in_plane;
        uint8_t *op = outb + g * out_plane;
        for (uint32_t oy = 0; oy < out_h; oy++) {
            for (uint32_t ox = 0; ox < out_w; ox++) {
                float acc[8];
                uint32_t cnt[8] = {0};
                bool first = true;
                for (uint32_t c = 0; c < 8; c++)
                    acc[c] = 0.0f;
                for (uint32_t dy = 0; dy < kh; dy++) {
                    int32_t iy = (int32_t)(oy * sh + dy) - (int32_t)pad_top;
                    if (iy < 0 || iy >= (int32_t)in_h)
                        continue;
                    for (uint32_t dx = 0; dx < kw; dx++) {
                        int32_t ix = (int32_t)(ox * sw + dx) - (int32_t)pad_left;
                        if (ix < 0 || ix >= (int32_t)in_w)
                            continue;
                        const uint8_t *ia = ip + iy * src_line + ix * 16;
                        for (uint32_t c = 0; c < 8; c++) {
                            float v = npu_load_f16(ia + c * 2);
                            if (method == 0) {
                                acc[c] += v;
                                cnt[c]++;
                            } else if (first) {
                                acc[c] = v;
                            } else if (method == 1) {
                                if (v > acc[c]) acc[c] = v;
                            } else {
                                if (v < acc[c]) acc[c] = v;
                            }
                        }
                        first = false;
                    }
                }
                uint8_t *oa = op + oy * out_w * 16 + ox * 16;
                for (uint32_t c = 0; c < 8; c++) {
                    float v = acc[c];
                    if (method == 0)
                        v = cnt[c] ? v / (float)cnt[c] : 0.0f;
                    npu_store_f16(oa + c * 2, v);
                }
            }
        }
        /* The task writes a window of the output tensor (RKNN splits a
         * pool into column halves), so rows go out with the tensor's line
         * stride from the task's destination address. */
        for (uint32_t oy = 0; oy < out_h; oy++)
            npu_dma_write(s, dst + g * dst_surf + oy * out_line,
                          op + oy * out_w * 16, out_w * 16);
    }
    npu_tmap_record(dst, dst_surf, out_extent);
    qemu_log_mask(LOG_UNIMP,
                  "rockchip-npu: PPU pool method=%u %ux%ux%u -> %ux%ux%u "
                  "k=%ux%u s=%ux%u pad=%u/%u src=0x%x dst=0x%x oline=0x%x "
                  "osurf=0x%x\n",
                  method, in_w, in_h, task->ppu_in_channels, out_w, out_h,
                  task->ppu_out_channels, kw, kh, sw, sh, pad_left, pad_top,
                  src, dst, out_line, dst_surf);
    g_free(inb);
    g_free(outb);
}

/* ======================================================================
 * INT8 Convolution Engine
 * ====================================================================== */

static void execute_convolution(RockchipNPUState *s, RocketNPUCore *core)
{
    RocketConvTask *task = &core->rfile;

    /* No unit enabled: the task only clocked its registers through the PC
     * (a runtime-executed op, see openrknn's CPU fallback). */
    if (task->enable_mask == 0) {
        core->chain_active = false;
        return;
    }
    if (!task->has_conv) {
        /* PPU pooling runs on its own; every other non-conv task is a DPU
         * data-movement / element-wise task. */
        if (task->enable_mask == 0x60)
            execute_ppu_task(s, core);
        else
            execute_dpu_task(s, core);
        core->chain_active = false;
        return;
    }
    if ((task->conv_con1 & 0x120) == 0x120) {
        execute_convolution_fp16(s, core);
        return;
    }
    /* Each submit carries one task, so a tile is its own reference point. */
    uint32_t first_src_addr = task->src_addr;
    uint32_t first_dst_addr = task->dst_addr;
    uint32_t out_w = task->output_width;
    uint32_t out_h = task->output_height;
    uint32_t out_c = task->output_channels;
    /* FC 1×1 mode: DATAIN_CHANNEL_REAL encodes slice size (64), not actual IC.
     * Use full input_channels for computation when CHANNEL_REAL < CHANNEL. */
    bool fc_1x1 = (task->input_channels_real < task->input_channels);
    uint32_t in_c_real = fc_1x1 ? task->input_channels : task->input_channels_real;
    uint32_t in_c = task->input_channels;
    uint32_t filt_w = task->weight_width;
    uint32_t filt_h = task->weight_height;
    uint32_t stride_x = task->stride_x;
    uint32_t stride_y = task->stride_y;
    uint32_t pad_left = task->pad_left;
    uint32_t pad_top = task->pad_top;
    bool depthwise = task->depthwise;

    uint32_t in_w = task->input_width;
    uint32_t in_h = task->input_height;

    uint32_t in_groups = DIV_ROUND_UP(in_c, NPU_FEATURE_ATOMIC_SIZE);

    /* DMA input stride: register values are in 4-byte units.
     * For tiled ops, the stride covers the full tensor (not just the tile). */
    uint32_t in_line_bytes = task->input_line_stride
        ? task->input_line_stride * 4
        : in_h * NPU_FEATURE_ATOMIC_SIZE;
    /* Input surface stride: always use W × line_bytes (= W × H × 16).
     * The register value encodes a hardware-internal DMA parameter that
     * doesn't directly map to a byte stride. Using it as stride * 4
     * produced wrong inter-surface offsets, causing MBv1 max_diff=230. */
    uint32_t in_surf_bytes = in_w * in_line_bytes;
    uint32_t in_buf_size = (in_groups > 1)
        ? (in_groups - 1) * in_surf_bytes + (in_w - 1) * in_line_bytes
          + in_h * NPU_FEATURE_ATOMIC_SIZE
        : (in_w - 1) * in_line_bytes + in_h * NPU_FEATURE_ATOMIC_SIZE;

    /* Weight kernel count: normally the padded output channel count.
     * But when output_channels_real < output_channels and > 2, the
     * weight packing skips channels beyond output_channels_real
     * (matching librocketnpu's fill_weights loop). */
    uint32_t wt_oc;
    if (depthwise) {
        wt_oc = 1;
    } else if (task->output_channels_real > 2 &&
               task->output_channels_real < out_c) {
        wt_oc = ALIGN_UP(task->output_channels_real, 2);
    } else {
        wt_oc = ALIGN_UP(MAX2(out_c, 2), 2);
    }
    uint32_t wt_ic = MAX2(in_c_real, NPU_FEATURE_ATOMIC_SIZE);
    uint32_t wt_ic_group = depthwise ? NPU_WEIGHT_ATOMIC_SIZE * 2
                                      : NPU_WEIGHT_ATOMIC_SIZE;
    uint32_t wt_buf_size = DIV_ROUND_UP(wt_oc, NPU_WEIGHT_ATOMIC_SIZE)
                         * DIV_ROUND_UP(wt_ic, wt_ic_group)
                         * filt_w * filt_h
                         * MIN2(wt_oc, NPU_WEIGHT_ATOMIC_SIZE)
                         * MIN2(wt_ic, wt_ic_group);

    uint32_t brdma_data_use = (task->brdma_cfg >> 1) & 0xf;
    bool bias_from_dma = (brdma_data_use >= 1);
    bool mul_from_dma = (brdma_data_use >= 3);
    uint32_t oc_pad = ALIGN_UP(MAX2(out_c, 32), 16);
    uint32_t bias_buf_size = oc_pad * sizeof(int32_t);

    /* Per-channel MUL scale buffer (int16, from BRDMA) */
    int16_t *mul_scale_buf = NULL;

    bool ew_bypass = (task->ew_cfg & 0x01);
    bool ew_op_bypass = (task->ew_cfg >> 1) & 1;
    bool ew_active = !ew_bypass && !ew_op_bypass;
    bool erdma_enabled = !(task->erdma_cfg & 0x01);
    uint8_t *ew_buf = NULL;

    uint32_t out_groups = DIV_ROUND_UP(out_c, NPU_FEATURE_ATOMIC_SIZE);
    uint32_t out_buf_size = out_groups * out_w * out_h * NPU_FEATURE_ATOMIC_SIZE;

    /* For tiled ops, src_addr is offset into the tensor, so
     * src_addr + in_buf_size may extend beyond the tensor's written extent.
     * Only DMA-read the tile's actual footprint and pad the rest. */
    uint32_t in_tile_footprint = (in_w > 0 ? (in_w - 1) : 0) * in_line_bytes
                                + in_h * NPU_FEATURE_ATOMIC_SIZE;
    if (in_groups > 1)
        in_tile_footprint += (in_groups - 1) * in_surf_bytes;
    if (in_tile_footprint > in_buf_size)
        in_tile_footprint = in_buf_size;
    uint8_t *in_buf = g_malloc(in_buf_size);
    memset(in_buf, (uint8_t)(int8_t)task->pad_value, in_buf_size);
    /* For tiled ops, src_addr = first_task_src + tile_y * in_line_bytes.
     * Convert to x-major offset: tile_y * 16.
     * Use relative offset from first task to avoid dependence on absolute
     * IOVA alignment (fixes vendor kernel — issues #20, #24). */
    uint32_t in_rel_offset = task->src_addr - first_src_addr;
    uint32_t in_tile_y = (in_line_bytes > 0) ? in_rel_offset / in_line_bytes : 0;
    uint32_t src_adj = task->src_addr - in_tile_y * in_line_bytes
                     + in_tile_y * NPU_FEATURE_ATOMIC_SIZE;
    npu_dma_read(s, src_adj, in_buf, in_tile_footprint);

    uint8_t *wt_buf = g_malloc0(wt_buf_size);
    int32_t *bias_buf = g_malloc0(bias_buf_size);
    uint8_t *out_buf = g_malloc0(out_buf_size);

    npu_dma_read(s, task->weight_addr, wt_buf, wt_buf_size);

    if (bias_from_dma && task->bias_addr != 0) {
        if (mul_from_dma) {
            /* RKNN BRDMA layout: groups of 8 channels per 64-byte chunk.
             * [0..31]: 8 × int32 bias, [32..47]: padding, [48..63]: 8 × int16 mul */
            uint32_t num_groups = oc_pad / 8;
            uint32_t total_brdma = num_groups * 64;
            uint8_t *brdma_raw = g_malloc0(total_brdma);
            npu_dma_read(s, task->bias_addr, brdma_raw, total_brdma);
            mul_scale_buf = g_malloc0(oc_pad * sizeof(int16_t));
            for (uint32_t g = 0; g < num_groups; g++) {
                uint8_t *chunk = brdma_raw + g * 64;
                memcpy(&bias_buf[g * 8], chunk, 8 * sizeof(int32_t));
                memcpy(&mul_scale_buf[g * 8], chunk + 48, 8 * sizeof(int16_t));
            }
            g_free(brdma_raw);
        } else {
            npu_dma_read(s, task->bias_addr, bias_buf, out_c * sizeof(int32_t));
        }
    }

    if (ew_active && erdma_enabled && task->ew_base_addr != 0) {
        uint32_t ew_buf_size = out_groups * out_w * out_h * NPU_FEATURE_ATOMIC_SIZE;
        ew_buf = g_malloc0(ew_buf_size);
        npu_dma_read(s, task->ew_base_addr, ew_buf, ew_buf_size);
    }

    uint32_t out_cvt_scale = task->out_cvt_scale;
    uint32_t out_cvt_shift = task->out_cvt_shift;
    int32_t out_cvt_offset = (int32_t)task->out_cvt_offset;
    int8_t pad_val = (int8_t)(task->pad_value & 0xff);

    for (uint32_t oy = 0; oy < out_h; oy++) {
        for (uint32_t ox = 0; ox < out_w; ox++) {
            for (uint32_t oc = 0; oc < out_c; oc++) {
                int32_t acc = 0;
                int32_t sum_inputs = 0;
                uint32_t ic_limit = depthwise ? 1 : in_c_real;
                uint32_t ic_base = depthwise ? oc : 0;

                for (uint32_t ky = 0; ky < filt_h; ky++) {
                    for (uint32_t kx = 0; kx < filt_w; kx++) {
                        int32_t iy = (int32_t)(oy * stride_y + ky) -
                                     (int32_t)pad_top;
                        int32_t ix = (int32_t)(ox * stride_x + kx) -
                                     (int32_t)pad_left;

                        for (uint32_t ic = 0; ic < ic_limit; ic++) {
                            int8_t in_val;
                            uint32_t abs_ic = ic_base + ic;

                            if (ix < 0 || ix >= (int32_t)in_w ||
                                iy < 0 || iy >= (int32_t)in_h) {
                                in_val = pad_val;
                            } else {
                                uint32_t g = abs_ic / NPU_FEATURE_ATOMIC_SIZE;
                                uint32_t c = abs_ic % NPU_FEATURE_ATOMIC_SIZE;
                                uint32_t off = g * in_surf_bytes
                                             + ix * in_line_bytes
                                             + iy * NPU_FEATURE_ATOMIC_SIZE;
                                in_val = (off + c < in_buf_size)
                                    ? (int8_t)in_buf[off + c] : pad_val;
                            }

                            int8_t w_val;
                            if (depthwise) {
                                w_val = read_weight(wt_buf, 0, abs_ic,
                                                    kx, ky, filt_w, filt_h,
                                                    in_c_real, 1, true);
                            } else {
                                /* Padded channels beyond wt_oc have zero weight */
                                if (oc >= wt_oc)
                                    w_val = 0;
                                else
                                    w_val = read_weight(wt_buf, oc, abs_ic,
                                                        kx, ky, filt_w, filt_h,
                                                        in_c_real, wt_oc, false);
                            }

                            acc += (int32_t)in_val * (int32_t)w_val;
                            sum_inputs += (int32_t)in_val;

                        }
                    }
                }

                /* BS_OW_OP: weight zero-point compensation.
                 * The CACC accumulates both the dot-product and OW_OP * input_sum,
                 * then truncates the combined result.  This ensures OW_OP is scaled
                 * by the same truncation factor as the accumulation — critical for
                 * UINT8 models where sum_inputs is large and would otherwise
                 * overwhelm the truncated accumulation. */
                /* BS_OW_OP: For standard path (no BRDMA MUL), the register
                 * value is the direct OW_OP.  For BRDMA path (per-channel
                 * MUL active), the register uses N-1 encoding. */
                {
                    int16_t ow_op = (int16_t)task->bs_ow_op;
                    if (mul_scale_buf)
                        ow_op = (int16_t)(task->bs_ow_op + 1);
                    if (ow_op)
                        acc += (int32_t)ow_op * sum_inputs;
                }
                acc = nvdla_truncate(acc, task->truncate_bits);

                /* SDP Pipeline: BS → BN → EW → OUT_CVT */
                {
                    bool bs_alu_src = (task->bs_cfg >> 8) & 1;
                    int32_t bs_alu_op = bs_alu_src ? bias_buf[oc]
                                                   : task->bs_alu_cfg;

                    /* Per-channel MUL: when MUL_SRC=DMA (bit 0 of bs_mul_cfg),
                     * override the scalar mul operand with per-channel value */
                    uint32_t eff_bs_mul_cfg = task->bs_mul_cfg;
                    if (mul_scale_buf && (task->bs_mul_cfg & 1)) {
                        int16_t per_ch_mul = mul_scale_buf[oc];
                        eff_bs_mul_cfg = (eff_bs_mul_cfg & 0x0000ffff) |
                                         ((uint32_t)(uint16_t)per_ch_mul << 16);
                    }
                    acc = apply_sdp_x_stage(acc, task->bs_cfg, bs_alu_op,
                                             eff_bs_mul_cfg,
                                             (int32_t)task->bs_relux_cmp);
                }

                acc = apply_sdp_x_stage(acc, task->bn_cfg,
                                         task->bn_alu_cfg,
                                         task->bn_mul_cfg,
                                         (int32_t)task->bn_relux_cmp);

                if (!ew_bypass) {
                    if (!ew_op_bypass) {
                        int32_t ew_operand = 0;
                        uint32_t ew_algo = (task->ew_cfg >> 16) & 0xf;

                        if (ew_buf != NULL) {
                            uint32_t og = oc / NPU_FEATURE_ATOMIC_SIZE;
                            uint32_t oc_within = oc % NPU_FEATURE_ATOMIC_SIZE;
                            uint32_t ew_off = npu_output_offset(og, ox, oy,
                                                                 out_w, out_h);
                            ew_operand = (int32_t)(int8_t)ew_buf[ew_off +
                                                                  oc_within];
                        }

                        switch (ew_algo) {
                        case 0: if (acc < ew_operand) acc = ew_operand; break;
                        case 1: if (acc > ew_operand) acc = ew_operand; break;
                        case 2: acc += ew_operand; break;
                        default: break;
                        }
                    }

                    bool ew_cvt_bypass = (task->ew_cfg >> 8) & 1;
                    if (!ew_cvt_bypass) {
                        acc += task->ew_cvt_offset;
                        uint32_t ew_trunc = (task->ew_cvt_scale >> 22) & 0x3ff;
                        acc = (int32_t)nvdla_truncate(acc, ew_trunc);
                    }

                    if (!((task->ew_cfg >> 9) & 1)) {
                        bool ew_relux_en = (task->ew_cfg >> 10) & 1;
                        if (ew_relux_en) {
                            if (acc < 0) acc = 0;
                            if (acc > (int32_t)task->ew_relux_cmp)
                                acc = (int32_t)task->ew_relux_cmp;
                        } else {
                            if (acc < 0) acc = 0;
                        }
                    }
                }

                int64_t scaled = nvdla_shift_right_round64(
                    (int64_t)acc * (int64_t)out_cvt_scale, out_cvt_shift);
                if (scaled > 65535) scaled = 65535;
                if (scaled < -65536) scaled = -65536;
                int32_t result = (int32_t)scaled + out_cvt_offset;
                if (result < -128) result = -128;
                if (result > 127) result = 127;

                uint32_t og = oc / NPU_FEATURE_ATOMIC_SIZE;
                uint32_t oc_within = oc % NPU_FEATURE_ATOMIC_SIZE;
                uint32_t out_off = npu_output_offset(og, ox, oy,
                                                      out_w, out_h);
                out_buf[out_off + oc_within] = (uint8_t)(int8_t)result;
            }
        }
    }

    /* Output DMA: write pixels into the activation BO at the positions
     * where the next op's input read will find them.  The input read
     * uses x-major: offset = g*surf + ix*line + iy*16.
     *
     * For tiled ops, dst_addr = tensor_base + tile_y * out_line (the tile
     * offset uses the outer/x stride).  But in x-major the tile offset
     * should be tile_y * 16 (inner/y stride).  We correct by computing
     * tile_y and adjusting the base address. */
    {
        uint32_t out_surf = task->output_surface_stride
            ? task->output_surface_stride
            : out_w * out_h * NPU_FEATURE_ATOMIC_SIZE;
        uint32_t out_line = (out_w > 0) ? out_surf / out_w
                                         : out_h * NPU_FEATURE_ATOMIC_SIZE;

        /* Recover tile_y from relative offset to first task's dst_addr.
         * For the first task, rel_offset = 0 → tile_y = 0 (no correction).
         * For subsequent tiles, rel_offset = tile_y * out_line.
         * Using relative offset avoids dependence on absolute IOVA alignment
         * (fixes vendor kernel — issues #20, #24). */
        uint32_t out_rel_offset = task->dst_addr - first_dst_addr;
        uint32_t tile_y = (out_line > 0) ? out_rel_offset / out_line : 0;
        uint32_t dst_base = task->dst_addr - tile_y * out_line
                          + tile_y * NPU_FEATURE_ATOMIC_SIZE;

        for (uint32_t g = 0; g < out_groups; g++) {
            for (uint32_t x = 0; x < out_w; x++) {
                uint32_t tile_off = g * out_w * out_h * NPU_FEATURE_ATOMIC_SIZE
                                  + x * out_h * NPU_FEATURE_ATOMIC_SIZE;
                uint32_t dma_addr = dst_base + g * out_surf + x * out_line;
                npu_dma_write(s, dma_addr,
                              out_buf + tile_off,
                              out_h * NPU_FEATURE_ATOMIC_SIZE);
            }
        }
    }

    /* Per-task output CRC + DMA trace for debugging */
    {
        uint16_t crc = 0xFFFF;
        for (uint32_t i = 0; i < out_buf_size; i++) {
            crc ^= (uint16_t)out_buf[i] << 8;
            for (int j = 0; j < 8; j++)
                crc = (crc & 0x8000) ? (crc << 1) ^ 0x1021 : crc << 1;
        }
        qemu_log_mask(LOG_UNIMP,
                      "rockchip-npu: task %s %ux%ux%u ic=%u "
                      "src=0x%x dst=0x%x surf_in=%u surf_out=%u "
                      "in[0:4]=%02x%02x%02x%02x out[0:4]=%02x%02x%02x%02x "
                      "crc=%04x\n",
                      depthwise ? "DW" : "CV",
                      out_w, out_h, out_c, in_c,
                      task->src_addr, task->dst_addr,
                      in_surf_bytes,
                      task->output_surface_stride,
                      in_buf[0], in_buf[1], in_buf[2], in_buf[3],
                      out_buf[0], out_buf[1], out_buf[2], out_buf[3],
                      crc);
    }

    g_free(in_buf);
    g_free(wt_buf);
    g_free(bias_buf);
    g_free(mul_scale_buf);
    g_free(ew_buf);
    g_free(out_buf);
}

/* ======================================================================
 * Job execution — process a complete regcmd buffer
 * ====================================================================== */

/* QEMU_NPU_PROFILE=1: one line per task with the host time spent executing
 * it and the host time since the previous task finished (what the guest did
 * in between: runtime, driver, submission).  A host script adds them up. */
static bool npu_profile(void)
{
    static int on = -1;

    if (on < 0)
        on = getenv("QEMU_NPU_PROFILE") ? 1 : 0;
    return on;
}

static int64_t npu_host_us(void)
{
    return qemu_clock_get_ns(QEMU_CLOCK_HOST) / 1000;
}

static bool npu_no_chain(void)
{
    static int off = -1;
    if (off < 0)
        off = getenv("QEMU_NPU_NO_CHAIN") ? 1 : 0;
    return off;
}

static void execute_job(RockchipNPUState *s, RocketNPUCore *core,
                        uint32_t base_addr, uint32_t encoded_amounts)
{
    uint32_t current_addr = base_addr;
    uint32_t current_count = (encoded_amounts + 1) * 2;
    uint32_t max_tasks = npu_no_chain() ? 1 : (core->pc_task_con & 0xfff);
    uint32_t tasks_done = 0;
    int64_t prof_t0 = npu_profile() ? npu_host_us() : 0;
    int64_t prof_gap = prof_t0 ? prof_t0 - core->prof_end_us : 0;

    if (max_tasks == 0) {
        max_tasks = 1;
    }

    /* First job on this core: start from a clean register file. */
    if (!core->rfile_valid) {
        memset(&core->rfile, 0, sizeof(core->rfile));
        core->rfile.stride_x = 1;
        core->rfile.stride_y = 1;
        core->rfile_valid = true;
        core->chain_active = false;
    }

    while (current_count > 0 && current_addr != 0) {
        if (current_count > NPU_MAX_REGCMD_ENTRIES) {
            qemu_log_mask(LOG_GUEST_ERROR,
                          "rockchip-npu: core%d: regcmd count %u exceeds max\n",
                          core->core_id, current_count);
            break;
        }

        uint64_t *entries = g_malloc(current_count * sizeof(uint64_t));
        npu_dma_read(s, current_addr, entries,
                     current_count * sizeof(uint64_t));

        /* Tensor record from the runtime's CPU fallback (openrknn): a
         * register-only task carrying the 'RKTM' marker in PC_VERSION. The
         * runtime wrote a tensor itself, so it reports the tensor's base
         * address and per-group plane; this keeps the tensor metadata cache
         * below current for NPU consumers.  It is not one of the model's
         * tasks: no ordinal, no dump, and the register file is untouched. */
        if ((entries[0] >> REGCMD_TARGET_SHIFT) == 0x1001 &&
            (entries[0] & REGCMD_REG_MASK) == 0x0000 &&
            ((entries[0] & REGCMD_VALUE_MASK) >> REGCMD_VALUE_SHIFT) ==
            NPU_TMAP_MAGIC) {
            RocketConvTask rec = core->rfile;
            parse_regcmd_buffer(&rec, entries, current_count);
            uint32_t plane = rec.dpu_cube_width * rec.dpu_cube_height * 16;
            uint32_t groups = DIV_ROUND_UP(rec.dpu_cube_channel_orig, 8);
            uint32_t surf = (rec.output_surface_stride >= plane) ?
                            rec.output_surface_stride : plane;
            if (rec.dst_addr && plane && groups) {
                npu_tmap_record(rec.dst_addr, surf, (groups - 1) * surf + plane);
                qemu_log_mask(LOG_UNIMP,
                              "rockchip-npu: tensor record base=0x%x surf=0x%x "
                              "extent=0x%x (%ux%ux%u ch)\n",
                              rec.dst_addr, surf, (groups - 1) * surf + plane,
                              rec.dpu_cube_width, rec.dpu_cube_height,
                              rec.dpu_cube_channel_orig);
            }
            g_free(entries);
            if (prof_t0) {
                int64_t t1 = npu_host_us();
                qemu_log_mask(LOG_UNIMP, "rockchip-npu: PROF rec exec_us=%lld gap_us=%lld\n",
                              (long long)(t1 - prof_t0), (long long)prof_gap);
                core->prof_end_us = t1;
            }
            break;
        }
        npu_task_ordinal++;

        /* The task ends at the PC_OPERATION_ENABLE write; the amount field
         * only bounds the buffer. */
        unsigned used = current_count;
        for (unsigned i = 0; i < current_count; i++) {
            if ((entries[i] >> REGCMD_TARGET_SHIFT) == 0x0081) {
                used = i + 1;
                break;
            }
        }
        if (npu_dump_all()) {
            for (unsigned di = 0; di < used; di++) {
                fprintf(npu_regcmd_dump, "%d %u %04x %04x %08x\n",
                        npu_task_ordinal, di,
                        (unsigned)(entries[di] >> REGCMD_TARGET_SHIFT),
                        (unsigned)(entries[di] & REGCMD_REG_MASK),
                        (unsigned)((entries[di] & REGCMD_VALUE_MASK) >>
                                   REGCMD_VALUE_SHIFT));
            }
        }
        for (unsigned di = 0; npu_want_dump_task() && di < used; di++) {
            qemu_log_mask(LOG_UNIMP,
                          "  regcmd[%u] = 0x%016llx (target=%04x reg=%04x val=%08x)\n",
                          di, (unsigned long long)entries[di],
                          (unsigned)(entries[di] >> 48),
                          (unsigned)(entries[di] & 0xFFFF),
                          (unsigned)((entries[di] >> 16) & 0xFFFFFFFF));
        }

        RocketConvTask *task = &core->rfile;
        parse_regcmd_buffer(task, entries, current_count);
        if (task->lut_loaded)
            task->lut_table_fn = npu_lut_identify(task->lut_le, task->lut_le_n,
                                                   task->lut_lo, task->lut_lo_n);
        if (task->lut_cfg && !(task->ew_cfg & 0x80))
            task->lut_fn = npu_lut_function(core);

        qemu_log_mask(LOG_UNIMP,
                      "rockchip-npu: task %d em=0x%x conv=%d %ux%ux%u -> "
                      "%ux%ux%u src=0x%x dst=0x%x rdma=0x%x lut=%d ew=0x%x "
                      "df=0x%x fm=0x%x rdcfg=0x%x\n",
                      npu_task_ordinal, task->enable_mask, task->has_conv,
                      task->input_width, task->input_height,
                      task->input_channels, task->output_width,
                      task->output_height, task->output_channels,
                      task->src_addr, task->dst_addr,
                      task->rdma_src_base_addr, task->lut_fn, task->ew_cfg,
                      task->data_format, task->feature_mode_cfg,
                      task->rdma_src_dma_cfg);
        execute_convolution(s, core);
        if (prof_t0) {
            int64_t t1 = npu_host_us();
            qemu_log_mask(LOG_UNIMP,
                          "rockchip-npu: PROF task=%d em=0x%x conv=%d "
                          "in=%ux%ux%u k=%ux%u out=%ux%ux%u exec_us=%lld gap_us=%lld\n",
                          npu_task_ordinal, task->enable_mask, task->has_conv,
                          task->input_width, task->input_height,
                          task->input_channels, task->weight_width,
                          task->weight_height, task->output_width,
                          task->output_height, task->output_channels,
                          (long long)(t1 - prof_t0), (long long)prof_gap);
            core->prof_end_us = t1;
            prof_t0 = 0;
        }

        /* Follow the template's chain pointers up to PC_TASK_CONTROL's
         * task_number (when QEMU_NPU_NO_CHAIN is unset and task_number > 1).
         * With ORKNN_SUBMIT_ONE=1 (task_number == 1) or QEMU_NPU_NO_CHAIN=1,
         * this runs exactly one task per OP_ENABLE. */
        tasks_done++;
        g_free(entries);
        if (tasks_done < max_tasks && task->next_base_addr &&
            task->next_reg_amounts) {
            current_addr = task->next_base_addr;
            current_count = (task->next_reg_amounts + 1) * 2;
            if (npu_profile()) {
                prof_t0 = npu_host_us();
                prof_gap = 0;
            }
            continue;
        }
        break;
    }

    npu_maybe_dump_act(s);
    if (npu_regcmd_dump)
        fflush(npu_regcmd_dump);
    core->pc_task_status = 0; /* execution complete */
    /* The vendor driver compares fuzz(INT_STATUS) against the INT_MASK the
     * job registered; different task types use different unit bits
     * (0x30/0xc0/0x300/0xc00).  Report exactly the requested units. */
    core->pc_irq_raw_status |= NPU_IDLE_RAW_BITS | core->pc_irq_mask;
    core->pc_irq_status = core->pc_irq_raw_status & core->pc_irq_mask;
    if (core->pc_irq_status) {
        int64_t now = qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL);
        timer_mod(core->irq_timer, now + 1000);
    }
}

/* ======================================================================
 * Deferred IRQ timer callback — fires after MMIO write returns to guest
 * ====================================================================== */

static void npu_irq_timer_cb(void *opaque)
{
    RocketNPUCore *core = opaque;
    if (npu_profile()) {
        qemu_log_mask(LOG_UNIMP, "rockchip-npu: PROF irq core%d status=0x%x us=%lld\n",
                      core->core_id, core->pc_irq_status, (long long)npu_host_us());
    }
    if (core->pc_irq_status) {
        qemu_irq_raise(core->irq);
    }
}

/* ======================================================================
 * MMIO read/write handlers
 * ====================================================================== */

/*
 * Rockchip IOMMU registers are embedded within the NPU's 0x10000 per-core
 * region at offsets 0x9000 and 0xa000. Forward these to the IOMMU model.
 */
static bool is_iommu_offset(hwaddr addr)
{
    return (addr >= 0x9000 && addr < 0x9100) ||
           (addr >= 0xa000 && addr < 0xa100);
}

static unsigned iommu_instance_for_offset(hwaddr addr, unsigned core_id)
{
    if (core_id == 0 && addr >= 0x9000 && addr < 0x9100) return 0;
    if (core_id == 0 && addr >= 0xa000 && addr < 0xa100) return 1;
    if (core_id == 1 && addr >= 0xa000 && addr < 0xa100) return 2;
    if (core_id == 2 && addr >= 0xa000 && addr < 0xa100) return 3;
    return 0;
}

static uint64_t rockchip_npu_read(void *opaque, hwaddr addr, unsigned size)
{
    RocketNPUCore *core = opaque;
    RockchipNPUState *s = container_of(core, RockchipNPUState,
                                       cores[core->core_id]);
    int64_t prof_us = npu_profile() ? npu_host_us() : 0;

    if (is_iommu_offset(addr) && s->rk_iommu) {
        unsigned inst = iommu_instance_for_offset(addr, core->core_id);
        return rk_iommu_instance_read(&s->rk_iommu->instances[inst],
                                       addr & 0xFF, size);
    }

    if (prof_us) {
        qemu_log_mask(LOG_UNIMP, "rockchip-npu: PROF mmio r core%d addr=0x%04lx us=%lld\n",
                      core->core_id, (unsigned long)addr, (long long)prof_us);
    }

    switch (addr) {
    case REG_PC_VERSION:
        return ROCKET_PC_VERSION;
    case REG_PC_VERSION_NUM:
        return ROCKET_PC_VERSION_NUM;
    case REG_PC_OP_ENABLE:
        return 0;
    case REG_PC_BASE_ADDRESS:
        return core->pc_base_addr;
    case REG_PC_REGISTER_AMOUNTS:
        return core->pc_reg_amounts;
    case REG_PC_IRQ_MASK:
        return core->pc_irq_mask;
    case REG_PC_IRQ_STATUS:
        return core->pc_irq_status;
    case REG_PC_IRQ_RAW_STATUS:
        return core->pc_irq_raw_status;
    case REG_PC_TASK_CON:
        return core->pc_task_con;
    case REG_PC_TASK_STATUS:
        return core->pc_task_status;
    default:
        if (addr < NPU_REGION_SIZE) {
            return core->regs[addr / 4];
        }
        return 0;
    }
}

static void rockchip_npu_write(void *opaque, hwaddr addr, uint64_t val,
                                unsigned size)
{
    RocketNPUCore *core = opaque;
    RockchipNPUState *s = container_of(core, RockchipNPUState,
                                       cores[core->core_id]);

    if (is_iommu_offset(addr) && s->rk_iommu) {
        unsigned inst = iommu_instance_for_offset(addr, core->core_id);
        hwaddr iommu_reg = addr & 0xFF;
        rk_iommu_instance_write(&s->rk_iommu->instances[inst],
                                 iommu_reg, val, size);
        /* Track the most recent ENABLE_PAGING globally */
        if (iommu_reg == RK_IOMMU_COMMAND && val == RK_IOMMU_CMD_ENABLE_PAGING) {
            s->rk_iommu->last_active_dte =
                s->rk_iommu->instances[inst].active_dte_addr;
        }
        return;
    }

    if (npu_profile()) {
        qemu_log_mask(LOG_UNIMP, "rockchip-npu: PROF mmio w core%d addr=0x%04lx val=0x%08llx us=%lld\n",
                      core->core_id, (unsigned long)addr, (unsigned long long)val,
                      (long long)npu_host_us());
    }

    if (addr < 0x40) {
        qemu_log_mask(LOG_UNIMP,
                      "rockchip-npu: core%d write addr=0x%04x val=0x%08x\n",
                      core->core_id, (unsigned)addr, (unsigned)val);
    }

    switch (addr) {
    case REG_PC_BASE_ADDRESS:
        core->pc_base_addr = (uint32_t)val;
        break;

    case REG_PC_REGISTER_AMOUNTS:
        core->pc_reg_amounts = (uint32_t)(val & 0xffff);
        break;

    case REG_PC_OP_ENABLE:
        if (val & 1) {
            qemu_log_mask(LOG_UNIMP,
                          "rockchip-npu: core%d OP_ENABLE! base=0x%08x amounts=%u\n",
                          core->core_id, core->pc_base_addr,
                          core->pc_reg_amounts);
            execute_job(s, core, core->pc_base_addr, core->pc_reg_amounts);
        }
        break;

    case REG_PC_IRQ_MASK:
        core->pc_irq_mask = (uint32_t)val;
        core->pc_irq_status = core->pc_irq_raw_status & core->pc_irq_mask;
        if (!core->pc_irq_status) {
            qemu_irq_lower(core->irq);
        }
        break;

    case REG_PC_IRQ_CLEAR:
        core->pc_irq_raw_status &= ~(uint32_t)val;
        core->pc_irq_raw_status |= NPU_IDLE_RAW_BITS; /* idle bits always set */
        core->pc_irq_status = core->pc_irq_raw_status & core->pc_irq_mask;
        if (!core->pc_irq_status) {
            qemu_irq_lower(core->irq);
        }
        break;

    case REG_PC_TASK_CON:
        core->pc_task_con = (uint32_t)val;
        break;

    default:
        if (addr < NPU_REGION_SIZE) {
            core->regs[addr / 4] = (uint32_t)val;
        }
        break;
    }
}

static const MemoryRegionOps rockchip_npu_ops = {
    .read = rockchip_npu_read,
    .write = rockchip_npu_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
    .impl = {
        .min_access_size = 4,
        .max_access_size = 4,
    },
};

/* ======================================================================
 * Device lifecycle
 * ====================================================================== */

static void rockchip_npu_realize(DeviceState *dev, Error **errp)
{
    RockchipNPUState *s = ROCKCHIP_NPU(dev);
    SysBusDevice *sbd = SYS_BUS_DEVICE(dev);
    char name[32];

    s->dma_as = &address_space_memory;
    npu_f16_lut_init();

    for (int i = 0; i < s->num_cores; i++) {
        RocketNPUCore *core = &s->cores[i];
        core->core_id = i;
        core->pc_irq_mask = 0;
        core->irq_timer = timer_new_ns(QEMU_CLOCK_VIRTUAL,
                                       npu_irq_timer_cb, core);

        snprintf(name, sizeof(name), "rockchip-npu-core%d", i);
        memory_region_init_io(&core->iomem, OBJECT(dev), &rockchip_npu_ops,
                              core, name, NPU_REGION_SIZE);
        sysbus_init_mmio(sbd, &core->iomem);
        sysbus_init_irq(sbd, &core->irq);
    }
}

static void rockchip_npu_reset(DeviceState *dev)
{
    RockchipNPUState *s = ROCKCHIP_NPU(dev);

    for (int i = 0; i < s->num_cores; i++) {
        RocketNPUCore *core = &s->cores[i];
        core->pc_base_addr = 0;
        core->pc_reg_amounts = 0;
        core->pc_irq_mask = 0;
        core->pc_irq_status = 0;
        core->pc_irq_raw_status = NPU_IDLE_RAW_BITS;
        core->pc_task_con = 0;
        core->pc_task_status = 0;
        if (core->irq_timer) {
            timer_del(core->irq_timer);
        }
        memset(core->regs, 0, sizeof(core->regs));
        memset(&core->rfile, 0, sizeof(core->rfile));
        core->rfile.stride_x = 1;
        core->rfile.stride_y = 1;
        core->rfile_valid = false;
        core->chain_active = false;
    }
    npu_tmap_next = 0;
    npu_tmap_count = 0;
    memset(npu_tmap, 0, sizeof(npu_tmap));
}

static const VMStateDescription vmstate_rockchip_npu_core = {
    .name = "rockchip-npu-core",
    .version_id = 1,
    .minimum_version_id = 1,
    .fields = (const VMStateField[]) {
        VMSTATE_UINT32(pc_base_addr, RocketNPUCore),
        VMSTATE_UINT32(pc_reg_amounts, RocketNPUCore),
        VMSTATE_UINT32(pc_irq_mask, RocketNPUCore),
        VMSTATE_UINT32(pc_irq_status, RocketNPUCore),
        VMSTATE_UINT32(pc_irq_raw_status, RocketNPUCore),
        VMSTATE_UINT32(pc_task_con, RocketNPUCore),
        VMSTATE_UINT32(pc_task_status, RocketNPUCore),
        VMSTATE_UINT32_ARRAY(regs, RocketNPUCore, NPU_REGION_SIZE / 4),
        VMSTATE_END_OF_LIST()
    }
};

static const VMStateDescription vmstate_rockchip_npu = {
    .name = "rockchip-npu",
    .version_id = 1,
    .minimum_version_id = 1,
    .fields = (const VMStateField[]) {
        VMSTATE_STRUCT_ARRAY(cores, RockchipNPUState, 3, 1,
                             vmstate_rockchip_npu_core, RocketNPUCore),
        VMSTATE_END_OF_LIST()
    }
};

static const Property rockchip_npu_properties[] = {
    DEFINE_PROP_UINT32("num-cores", RockchipNPUState, num_cores, 3),
};

static void rockchip_npu_class_init(ObjectClass *klass, const void *data)
{
    DeviceClass *dc = DEVICE_CLASS(klass);

    dc->realize = rockchip_npu_realize;
    device_class_set_legacy_reset(dc, rockchip_npu_reset);
    dc->vmsd = &vmstate_rockchip_npu;
    dc->desc = "Rockchip RK3588 NPU (3-core, INT8 convolution engine)";
    device_class_set_props(dc, rockchip_npu_properties);
}

static const TypeInfo rockchip_npu_info = {
    .name = TYPE_ROCKCHIP_NPU,
    .parent = TYPE_SYS_BUS_DEVICE,
    .instance_size = sizeof(RockchipNPUState),
    .class_init = rockchip_npu_class_init,
};

static void rockchip_npu_register(void)
{
    type_register_static(&rockchip_npu_info);
}

type_init(rockchip_npu_register)
