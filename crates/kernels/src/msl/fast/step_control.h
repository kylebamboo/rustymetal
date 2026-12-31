#ifndef RX_STEP_CONTROL_H
#define RX_STEP_CONTROL_H

// Wire layout mirrored in step_control.rs.
enum : uint {
    RX_STEP_CONTROL_MAGIC = 0x52585343u,
    RX_MAX_GRAPH_SLOTS = 16u,
    RX_MAX_SLOT_LORA_HEADS = 4u,
    RX_MAX_LORA_BANK_HEADS = 16u,
    RX_NO_LORA_HEAD = 0xffffu,
    RX_MODALITY_TEXT = 1u << 0,
    RX_MODALITY_IMAGE = 1u << 1,
    RX_MODALITY_AUDIO = 1u << 2,
    RX_MODALITY_ALL = RX_MODALITY_TEXT | RX_MODALITY_IMAGE | RX_MODALITY_AUDIO,
    RX_SLOT_ACTIVE = 1u,
    RX_SLOT_MODALITY_SHIFT = 1u,
    RX_WSP_FLAG_ENABLE = 1u << 0,
    RX_WSP_FLAG_LOOP_ON = 1u << 1,
    RX_WSP_FLAG_CODA_ON = 1u << 2,
    RX_WSP_FLAG_MTP_ON = 1u << 3,
};

struct alignas(64) SlotControl {
    uint token_id;
    uint position;
    uint seq_len;
    uint swa_write_row;
    uint sealed_len;
    uint tail_len;
    uint paged_write_block;
    uint paged_num_blocks;
    float attn_temp_scale;
    uint slot_flags;
    ushort lora_head_idx[RX_MAX_SLOT_LORA_HEADS];
    float lora_head_scale[RX_MAX_SLOT_LORA_HEADS];
};

struct alignas(64) StepControlBlock {
    uint magic;
    uint step_epoch;
    uint active_slots;
    uint bucket_slots;
    uint loop_depth;
    uint max_vis_len;
    uint dyadic_blocks;
    uint dyadic_top_k;
    uint wsp_flags;
    float wsp_scales[3];
    ushort wsp_head_idx;
    ushort _pad0;
    uint ple_slot_idx;
    uint _pad1[2];
    SlotControl slots[RX_MAX_GRAPH_SLOTS];
    uint head_modality_mask[RX_MAX_LORA_BANK_HEADS];
};

#define RX_ASSERT_OFFSET(type, field, bytes) \
    static_assert(__builtin_offsetof(type, field) == bytes, #type "." #field " offset")
static_assert(sizeof(SlotControl) == 64 && alignof(SlotControl) == 64, "SlotControl ABI");
RX_ASSERT_OFFSET(SlotControl, token_id, 0);
RX_ASSERT_OFFSET(SlotControl, position, 4);
RX_ASSERT_OFFSET(SlotControl, seq_len, 8);
RX_ASSERT_OFFSET(SlotControl, swa_write_row, 12);
RX_ASSERT_OFFSET(SlotControl, sealed_len, 16);
RX_ASSERT_OFFSET(SlotControl, tail_len, 20);
RX_ASSERT_OFFSET(SlotControl, paged_write_block, 24);
RX_ASSERT_OFFSET(SlotControl, paged_num_blocks, 28);
RX_ASSERT_OFFSET(SlotControl, attn_temp_scale, 32);
RX_ASSERT_OFFSET(SlotControl, slot_flags, 36);
RX_ASSERT_OFFSET(SlotControl, lora_head_idx, 40);
RX_ASSERT_OFFSET(SlotControl, lora_head_scale, 48);

static_assert(sizeof(StepControlBlock) == 1152 && alignof(StepControlBlock) == 64, "StepControlBlock ABI");
RX_ASSERT_OFFSET(StepControlBlock, magic, 0);
RX_ASSERT_OFFSET(StepControlBlock, step_epoch, 4);
RX_ASSERT_OFFSET(StepControlBlock, active_slots, 8);
RX_ASSERT_OFFSET(StepControlBlock, bucket_slots, 12);
RX_ASSERT_OFFSET(StepControlBlock, loop_depth, 16);
RX_ASSERT_OFFSET(StepControlBlock, max_vis_len, 20);
RX_ASSERT_OFFSET(StepControlBlock, dyadic_blocks, 24);
RX_ASSERT_OFFSET(StepControlBlock, dyadic_top_k, 28);
RX_ASSERT_OFFSET(StepControlBlock, wsp_flags, 32);
RX_ASSERT_OFFSET(StepControlBlock, wsp_scales, 36);
RX_ASSERT_OFFSET(StepControlBlock, wsp_head_idx, 48);
RX_ASSERT_OFFSET(StepControlBlock, _pad0, 50);
RX_ASSERT_OFFSET(StepControlBlock, ple_slot_idx, 52);
RX_ASSERT_OFFSET(StepControlBlock, _pad1, 56);
RX_ASSERT_OFFSET(StepControlBlock, slots, 64);
RX_ASSERT_OFFSET(StepControlBlock, head_modality_mask, 1088);
#undef RX_ASSERT_OFFSET

#endif
