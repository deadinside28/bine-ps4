// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// generated from Mesa src/amd/registers/gfx7.json (MIT) by tools/gen_gcn_tables.py;
// do not edit.  PS4/Liverpool extensions are marked in the generator.
#pragma once

// VsOutputConfig: SPI_VS_OUT_CONFIG
#define GCN_FIELDS_VsOutputConfig \
    u32 : 1; \
    u32 export_count_min_one : 5; \
    u32 half_pack : 1; \
    u32 : 25;

// PsInputControl: SPI_PS_INPUT_CNTL_0
#define GCN_FIELDS_PsInputControl \
    u32 input_offset : 5; \
    u32 use_default : 1; \
    u32 : 2; \
    u32 default_value : 2; \
    u32 flat_shade : 1; \
    u32 : 21;

// PsInput: SPI_PS_INPUT_ENA
#define GCN_FIELDS_PsInput \
    u32 persp_sample_ena : 1; \
    u32 persp_center_ena : 1; \
    u32 persp_centroid_ena : 1; \
    u32 persp_pull_model_ena : 1; \
    u32 linear_sample_ena : 1; \
    u32 linear_center_ena : 1; \
    u32 linear_centroid_ena : 1; \
    u32 line_stipple_tex_ena : 1; \
    u32 pos_x_float_ena : 1; \
    u32 pos_y_float_ena : 1; \
    u32 pos_z_float_ena : 1; \
    u32 pos_w_float_ena : 1; \
    u32 front_face_ena : 1; \
    u32 ancillary_ena : 1; \
    u32 sample_coverage_ena : 1; \
    u32 pos_fixed_pt_ena : 1; \
    u32 : 16;

// BarycentricControl: SPI_BARYC_CNTL
#define GCN_FIELDS_BarycentricControl \
    u32 : 24; \
    u32 front_face_all_bits : 1; \
    u32 : 7;

// ShaderPosFormat: SPI_SHADER_POS_FORMAT
#define GCN_FIELDS_ShaderPosFormat \
    ShaderExportComp pos0 : 4; \
    ShaderExportComp pos1 : 4; \
    ShaderExportComp pos2 : 4; \
    ShaderExportComp pos3 : 4; \
    u32 : 16;

// ClipperControl: PA_CL_CLIP_CNTL
#define GCN_FIELDS_ClipperControl \
    u32 user_clip_plane_enable : 6; \
    u32 : 10; \
    u32 clip_disable : 1; \
    u32 : 2; \
    ClipSpace clip_space : 1; \
    u32 : 1; \
    PrimKillCond vtx_kill_or : 1; \
    u32 dx_rasterization_kill : 1; \
    u32 : 1; \
    u32 dx_linear_attr_clip_enable : 1; \
    u32 : 1; \
    u32 zclip_near_disable : 1; \
    u32 zclip_far_disable : 1; \
    u32 : 4;

// PolygonControl: PA_SU_SC_MODE_CNTL
#define GCN_FIELDS_PolygonControl \
    u32 cull_front : 1; \
    u32 cull_back : 1; \
    FrontFace front_face : 1; \
    u32 enable_polygon_mode : 2; \
    PolygonMode polygon_mode_front : 3; \
    PolygonMode polygon_mode_back : 3; \
    u32 enable_polygon_offset_front : 1; \
    u32 enable_polygon_offset_back : 1; \
    u32 enable_polygon_offset_para : 1; \
    u32 : 2; \
    u32 enable_window_offset : 1; \
    u32 : 2; \
    ProvokingVtxLast provoking_vtx_last : 1; \
    u32 persp_corr_dis : 1; \
    u32 multi_prim_ib_ena : 1; \
    u32 : 10;

// VsOutputControl: PA_CL_VS_OUT_CNTL
#define GCN_FIELDS_VsOutputControl \
    u32 clip_distance_enable : 8; \
    u32 cull_distance_enable : 8; \
    u32 use_vtx_point_size : 1; \
    u32 use_vtx_edge_flag : 1; \
    u32 use_vtx_render_target_idx : 1; \
    u32 use_vtx_viewport_idx : 1; \
    u32 use_vtx_kill_flag : 1; \
    u32 vs_out_misc_enable : 1; \
    u32 vs_out_ccdist0_enable : 1; \
    u32 vs_out_ccdist1_enable : 1; \
    u32 vs_out_misc_side_bus_ena : 1; \
    u32 use_vtx_gs_cut_flag : 1; \
    u32 : 6;

// ModeControl: PA_SC_MODE_CNTL_0
#define GCN_FIELDS_ModeControl \
    u32 msaa_enable : 1; \
    u32 vport_scissor_enable : 1; \
    u32 line_stripple_enable : 1; \
    u32 send_unlit_stiles_to_pkr : 1; \
    u32 : 28;

// ViewportControl: PA_CL_VTE_CNTL
#define GCN_FIELDS_ViewportControl \
    u32 xscale_enable : 1; \
    u32 xoffset_enable : 1; \
    u32 yscale_enable : 1; \
    u32 yoffset_enable : 1; \
    u32 zscale_enable : 1; \
    u32 zoffset_enable : 1; \
    u32 : 2; \
    u32 xy_transformed : 1; \
    u32 z_transformed : 1; \
    u32 w_transformed : 1; \
    u32 perfcounter_ref : 1; \
    u32 : 20;

// AaConfig: PA_SC_AA_CONFIG
#define GCN_FIELDS_AaConfig \
    u32 msaa_num_samples : 3; \
    u32 : 1; \
    u32 aa_mask_centroid_dtmn : 1; \
    u32 : 8; \
    u32 max_sample_dst : 4; \
    u32 : 3; \
    u32 msaa_exposed_samples : 3; \
    u32 : 1; \
    u32 detail_to_exposed_mode : 2; \
    u32 : 6;

// ShaderStageEnable: VGT_SHADER_STAGES_EN
#define GCN_FIELDS_ShaderStageEnable \
    u32 ls_en : 2; \
    u32 hs_en : 1; \
    u32 es_en : 2; \
    u32 gs_en : 1; \
    u32 vs_en : 2; \
    u32 dynamic_hs : 1; \
    u32 : 23;

// GsInstances: VGT_GS_INSTANCE_CNT
#define GCN_FIELDS_GsInstances \
    u32 enable : 2; \
    u32 count : 6; \
    u32 : 24;

// RingOffset: VGT_GSVS_RING_OFFSET_1
#define GCN_FIELDS_RingOffset \
    u32 offset : 15; \
    u32 : 17;

// GsOutPrimitiveType: VGT_GS_OUT_PRIM_TYPE
#define GCN_FIELDS_GsOutPrimitiveType \
    GsOutputPrimitiveType outprim_type : 6; \
    GsOutputPrimitiveType outprim_type1 : 6; \
    GsOutputPrimitiveType outprim_type2 : 6; \
    GsOutputPrimitiveType outprim_type3 : 6; \
    u32 reserved : 3; \
    u32 unique_type_per_stream : 1; \
    u32 : 4;

// GsMode: VGT_GS_MODE
#define GCN_FIELDS_GsMode \
    GsScenario mode : 3; \
    u32 : 1; \
    u32 cut_mode : 2; \
    u32 : 5; \
    u32 gs_c_pack_en : 1; \
    u32 : 1; \
    u32 es_passthru : 1; \
    u32 compute_mode : 1; \
    u32 fast_compute_mode : 1; \
    u32 element_info_en : 1; \
    u32 partial_thd_at_eoi : 1; \
    u32 suppress_cuts : 1; \
    u32 es_write_optimize : 1; \
    u32 gs_write_optimize : 1; \
    u32 onchip : 2; \
    u32 : 9;

// GsOnchip: VGT_GS_ONCHIP_CNTL
#define GCN_FIELDS_GsOnchip \
    u32 es_verts_per_subgroup : 11; \
    u32 gs_prims_per_subgroup : 11; \
    u32 : 10;

// StreamOutControl: CP_STRMOUT_CNTL
#define GCN_FIELDS_StreamOutControl \
    u32 offset_update_done : 1; \
    u32 : 31;

// StreamOutConfig: VGT_STRMOUT_CONFIG
#define GCN_FIELDS_StreamOutConfig \
    u32 streamout_0_en : 1; \
    u32 streamout_1_en : 1; \
    u32 streamout_2_en : 1; \
    u32 streamout_3_en : 1; \
    u32 rast_stream : 3; \
    u32 : 1; \
    u32 rast_stream_mask : 4; \
    u32 : 19; \
    u32 use_rast_stream_mask : 1;

// StreamOutBufferConfig: VGT_STRMOUT_BUFFER_CONFIG
#define GCN_FIELDS_StreamOutBufferConfig \
    u32 stream_0_buf_en : 4; \
    u32 stream_1_buf_en : 4; \
    u32 stream_2_buf_en : 4; \
    u32 stream_3_buf_en : 4; \
    u32 : 16;

// LsHsConfig: VGT_LS_HS_CONFIG
#define GCN_FIELDS_LsHsConfig \
    u32 num_patches : 8; \
    u32 hs_input_control_points : 6; \
    u32 hs_output_control_points : 6; \
    u32 : 12;

// TessellationConfig: VGT_TF_PARAM
#define GCN_FIELDS_TessellationConfig \
    TessellationType type : 2; \
    TessellationPartitioning partitioning : 3; \
    TessellationTopology topology : 3; \
    u32 : 24;

// BlendControl: CB_BLEND0_CONTROL
#define GCN_FIELDS_BlendControl \
    BlendFactor color_src_factor : 5; \
    BlendFunc color_func : 3; \
    BlendFactor color_dst_factor : 5; \
    u32 : 3; \
    BlendFactor alpha_src_factor : 5; \
    BlendFunc alpha_func : 3; \
    BlendFactor alpha_dst_factor : 5; \
    u32 separate_alpha_blend : 1; \
    u32 enable : 1; \
    u32 disable_rop3 : 1;

// ColorControl: CB_COLOR_CONTROL
#define GCN_FIELDS_ColorControl \
    u32 disable_dual_quad : 1; \
    u32 : 2; \
    u32 degamma_enable : 1; \
    OperationMode mode : 3; \
    u32 : 9; \
    LogicOp rop3 : 8; \
    u32 : 8;

// DepthShaderControl: DB_SHADER_CONTROL
#define GCN_FIELDS_DepthShaderControl \
    u32 z_export_enable : 1; \
    u32 stencil_test_val_export_enable : 1; \
    u32 stencil_op_val_export_enable : 1; \
    u32 : 1; \
    ZOrder z_order : 2; \
    u32 kill_enable : 1; \
    u32 coverage_to_mask_enable : 1; \
    u32 mask_export_enable : 1; \
    u32 exec_on_hier_fail : 1; \
    u32 exec_on_noop : 1; \
    u32 alpha_to_mask_disable : 1; \
    u32 depth_before_shader : 1; \
    ConservativeDepth conservative_z_export : 2; \
    u32 : 17;

// DepthControl: DB_DEPTH_CONTROL
#define GCN_FIELDS_DepthControl \
    u32 stencil_enable : 1; \
    u32 depth_enable : 1; \
    u32 depth_write_enable : 1; \
    u32 depth_bounds_enable : 1; \
    CompareFunc depth_func : 3; \
    u32 backface_enable : 1; \
    CompareFunc stencil_ref_func : 3; \
    u32 : 9; \
    CompareFunc stencil_bf_func : 3; \
    u32 : 7; \
    u32 enable_color_writes_on_depth_fail : 1; \
    u32 disable_color_writes_on_depth_pass : 1;

// StencilControl: DB_STENCIL_CONTROL
#define GCN_FIELDS_StencilControl \
    StencilFunc stencil_fail_front : 4; \
    StencilFunc stencil_zpass_front : 4; \
    StencilFunc stencil_zfail_front : 4; \
    StencilFunc stencil_fail_back : 4; \
    StencilFunc stencil_zpass_back : 4; \
    StencilFunc stencil_zfail_back : 4; \
    u32 : 8;

// DepthRenderControl: DB_RENDER_CONTROL
#define GCN_FIELDS_DepthRenderControl \
    u32 depth_clear_enable : 1; \
    u32 stencil_clear_enable : 1; \
    u32 depth_copy : 1; \
    u32 stencil_copy : 1; \
    u32 resummarize_enable : 1; \
    u32 stencil_compress_disable : 1; \
    u32 depth_compress_disable : 1; \
    u32 copy_centroid : 1; \
    u32 copy_sample : 1; \
    u32 decompress_enable : 1; \
    u32 : 22;

// DepthView: DB_DEPTH_VIEW
#define GCN_FIELDS_DepthView \
    u32 slice_start : 11; \
    u32 : 2; \
    u32 slice_max : 11; \
    u32 z_read_only : 1; \
    u32 stencil_read_only : 1; \
    u32 : 6;

// DepthRenderOverride: DB_RENDER_OVERRIDE
#define GCN_FIELDS_DepthRenderOverride \
    ForceEnable force_hiz_enable : 2; \
    ForceEnable force_his_enable0 : 2; \
    ForceEnable force_his_enable1 : 2; \
    u32 force_shader_z_order : 1; \
    u32 fast_z_disable : 1; \
    u32 fast_stencil_disable : 1; \
    u32 noop_cull_disable : 1; \
    u32 force_color_kill : 1; \
    u32 force_z_read : 1; \
    u32 force_stencil_read : 1; \
    ForceEnable force_full_z_range : 2; \
    u32 force_qc_smask_conflict : 1; \
    u32 disable_viewport_clamp : 1; \
    u32 ignore_sc_zrange : 1; \
    u32 disable_fully_covered : 1; \
    ForceSumm force_z_limit_summ : 2; \
    u32 max_tiles_in_dtt : 5; \
    u32 disable_tile_rate_tiles : 1; \
    u32 force_z_dirty : 1; \
    u32 force_stencil_dirty : 1; \
    u32 force_z_valid : 1; \
    u32 force_stencil_valid : 1; \
    u32 preserve_compression : 1;

// Eqaa: DB_EQAA
#define GCN_FIELDS_Eqaa \
    u32 max_anchor_samples : 1; \
    u32 : 3; \
    u32 ps_iter_samples : 3; \
    u32 : 1; \
    u32 mask_export_num_samples : 3; \
    u32 : 1; \
    u32 alpha_to_mask_num_samples : 3; \
    u32 : 1; \
    u32 high_quality_intersections : 1; \
    u32 incoherent_eqaa_reads : 1; \
    u32 interpolate_comp_z : 1; \
    u32 interpolate_src_z : 1; \
    u32 static_anchor_associations : 1; \
    u32 alpha_to_mask_eqaa_disable : 1; \
    u32 : 2; \
    u32 overrasterization_amount : 3; \
    u32 enable_postz_overrasterization : 1; \
    u32 : 4;

// ColorBuffer.pitch: CB_COLOR0_PITCH
#define GCN_FIELDS_ColorBuffer_pitch \
    u32 tile_max : 11; \
    u32 : 9; \
    u32 fmask_tile_max : 11; \
    u32 : 1;

// ColorBuffer.slice: CB_COLOR0_SLICE
#define GCN_FIELDS_ColorBuffer_slice \
    u32 tile_max : 22; \
    u32 : 10;

// ColorBuffer.view: CB_COLOR0_VIEW
#define GCN_FIELDS_ColorBuffer_view \
    u32 slice_start : 11; \
    u32 : 2; \
    u32 slice_max : 11; \
    u32 : 8;

// ColorBuffer.Color0Info: CB_COLOR0_INFO
#define GCN_FIELDS_ColorBuffer_Color0Info \
    EndianSwap endian : 2; \
    u32 format : 5; \
    u32 linear_general : 1; \
    u32 number_type : 3; \
    SwapMode comp_swap : 2; \
    u32 fast_clear : 1; \
    u32 compression : 1; \
    u32 blend_clamp : 1; \
    u32 blend_bypass : 1; \
    u32 simple_float : 1; \
    RoundMode round_mode : 1; \
    u32 cmask_is_linear : 1; \
    u32 blend_opt_dont_rd_dst : 3; \
    u32 blend_opt_discard_pixel : 3; \
    u32 fmask_compression_disable_ci : 1; \
    u32 fmask_compress_1frag_only : 1; \
    u32 dcc_enable : 1; \
    u32 cmask_addr_type : 2; \
    u32 alt_tile_mode : 1;

// ColorBuffer.Color0Attrib: CB_COLOR0_ATTRIB
#define GCN_FIELDS_ColorBuffer_Color0Attrib \
    TileMode tile_mode_index : 5; \
    u32 fmask_tile_mode_index : 5; \
    u32 fmask_bank_height : 2; \
    u32 num_samples_log2 : 3; \
    u32 num_fragments_log2 : 2; \
    u32 force_dst_alpha_1 : 1; \
    u32 : 14;

// ColorBuffer.cmask_slice: CB_COLOR0_CMASK_SLICE
#define GCN_FIELDS_ColorBuffer_cmask_slice \
    u32 tile_max : 14; \
    u32 : 18;

// ColorBuffer.fmask_slice: CB_COLOR0_FMASK_SLICE
#define GCN_FIELDS_ColorBuffer_fmask_slice \
    u32 tile_max : 14; \
    u32 : 18;

// DepthBuffer.ZInfo: DB_Z_INFO
#define GCN_FIELDS_DepthBuffer_ZInfo \
    ZFormat format : 2; \
    u32 num_samples : 2; \
    u32 : 9; \
    u32 tile_split : 3; \
    u32 : 4; \
    u32 tile_mode_index : 3; \
    u32 decompress_on_n_zplanes : 4; \
    u32 allow_expclear : 1; \
    u32 read_size : 1; \
    u32 tile_surface_enable : 1; \
    u32 clear_disallowed : 1; \
    u32 zrange_precision : 1;

// DepthBuffer.stencil_info: DB_STENCIL_INFO
#define GCN_FIELDS_DepthBuffer_stencil_info \
    StencilFormat format : 1; \
    u32 : 31;

// DepthBuffer.depth_size: DB_DEPTH_SIZE
#define GCN_FIELDS_DepthBuffer_depth_size \
    u32 pitch_tile_max : 11; \
    u32 height_tile_max : 11; \
    u32 : 10;

// DepthBuffer.depth_slice: DB_DEPTH_SLICE
#define GCN_FIELDS_DepthBuffer_depth_slice \
    u32 tile_max : 22; \
    u32 : 10;

// ShaderProgram.settings: SPI_SHADER_PGM_RSRC1_PS, SPI_SHADER_PGM_RSRC2_PS
#define GCN_FIELDS_ShaderProgram_settings \
    u32 num_vgprs : 6; \
    u32 num_sgprs : 4; \
    u32 priority : 2; \
    FpRoundMode fp_round_mode32 : 2; \
    FpRoundMode fp_round_mode64 : 2; \
    FpDenormMode fp_denorm_mode32 : 2; \
    FpDenormMode fp_denorm_mode64 : 2; \
    u32 : 4; \
    u32 vgpr_comp_cnt : 2; \
    u32 : 6; \
    u32 scratch_en : 1; \
    u32 num_user_regs : 5; \
    u32 : 1; \
    u32 oc_lds_en : 1; \
    u32 : 24;

// ComputeProgram.settings: COMPUTE_PGM_RSRC1, COMPUTE_PGM_RSRC2
#define GCN_FIELDS_ComputeProgram_settings \
    u32 num_vgprs : 6; \
    u32 num_sgprs : 4; \
    u32 : 2; \
    FpRoundMode fp_round_mode32 : 2; \
    FpRoundMode fp_round_mode64 : 2; \
    FpDenormMode fp_denorm_mode32 : 2; \
    FpDenormMode fp_denorm_mode64 : 2; \
    u32 : 12; \
    u32 scratch_en : 1; \
    u32 num_user_regs : 5; \
    u32 : 1; \
    u32 tgid_enable : 3; \
    u32 : 5; \
    u32 lds_dwords : 9; \
    u32 : 8;

