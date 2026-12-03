#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# bbport: generate the gcn register field blocks and the GCN3 ISA table from open AMD
# descriptions.  Data sources:
#   * Mesa src/amd/registers/gfx7.json (MIT) -- register offsets, field bits, enums.
#   * Mesa src/amd/compiler/aco_opcodes.py (MIT, Tag mesa-25.1.5) -- GFX7 instruction
#     opcode numbers.
# The build never runs this script; the generated files are checked in.
"""Generate gpu/gcn/regs_gfx7.inc, gpu/gcn/regs_gfx7_check.h and gpu/gcn/isa_table.inc."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
GCN = ROOT / "gpu" / "gcn"

# ---------------------------------------------------------------------------------------------
# Register layouts.  Every field names the Mesa (gfx7) field it comes from; explicit
# ("ext", bit, width) entries are PS4/Liverpool extensions that Mesa's gfx7 database does not
# describe (kept for compatibility with the ABI the game was compiled against).
# ---------------------------------------------------------------------------------------------


def F(name, src, ctype="u32"):
    return {"name": name, "src": src, "type": ctype}


def E(name, bit, width, ctype="u32"):
    return {"name": name, "ext": (bit, width), "type": ctype}


SPECS = {}


def simple(struct, reg, fields, bits=32):
    SPECS[struct] = {"regs": [reg], "fields": fields, "bits": bits}


simple("VsOutputConfig", "SPI_VS_OUT_CONFIG", [
    F("export_count_min_one", "VS_EXPORT_COUNT"),
    F("half_pack", "VS_HALF_PACK"),
])
simple("PsInputControl", "SPI_PS_INPUT_CNTL_0", [
    E("input_offset", 0, 5), E("use_default", 5, 1),
    E("default_value", 8, 2), E("flat_shade", 10, 1),
])
simple("PsInput", "SPI_PS_INPUT_ENA", [
    F("persp_sample_ena", "PERSP_SAMPLE_ENA"),
    F("persp_center_ena", "PERSP_CENTER_ENA"),
    F("persp_centroid_ena", "PERSP_CENTROID_ENA"),
    F("persp_pull_model_ena", "PERSP_PULL_MODEL_ENA"),
    F("linear_sample_ena", "LINEAR_SAMPLE_ENA"),
    F("linear_center_ena", "LINEAR_CENTER_ENA"),
    F("linear_centroid_ena", "LINEAR_CENTROID_ENA"),
    F("line_stipple_tex_ena", "LINE_STIPPLE_TEX_ENA"),
    F("pos_x_float_ena", "POS_X_FLOAT_ENA"),
    F("pos_y_float_ena", "POS_Y_FLOAT_ENA"),
    F("pos_z_float_ena", "POS_Z_FLOAT_ENA"),
    F("pos_w_float_ena", "POS_W_FLOAT_ENA"),
    F("front_face_ena", "FRONT_FACE_ENA"),
    F("ancillary_ena", "ANCILLARY_ENA"),
    F("sample_coverage_ena", "SAMPLE_COVERAGE_ENA"),
    F("pos_fixed_pt_ena", "POS_FIXED_PT_ENA"),
])
simple("BarycentricControl", "SPI_BARYC_CNTL", [
    F("front_face_all_bits", "FRONT_FACE_ALL_BITS"),
])
simple("ShaderPosFormat", "SPI_SHADER_POS_FORMAT", [
    F("pos0", "POS0_EXPORT_FORMAT", "ShaderExportComp"),
    F("pos1", "POS1_EXPORT_FORMAT", "ShaderExportComp"),
    F("pos2", "POS2_EXPORT_FORMAT", "ShaderExportComp"),
    F("pos3", "POS3_EXPORT_FORMAT", "ShaderExportComp"),
])
simple("ClipperControl", "PA_CL_CLIP_CNTL", [
    F("user_clip_plane_enable", ("UCP_ENA_0", "UCP_ENA_5")),
    F("clip_disable", "CLIP_DISABLE"),
    F("clip_space", "DX_CLIP_SPACE_DEF", "ClipSpace"),
    F("vtx_kill_or", "VTX_KILL_OR", "PrimKillCond"),
    F("dx_rasterization_kill", "DX_RASTERIZATION_KILL"),
    F("dx_linear_attr_clip_enable", "DX_LINEAR_ATTR_CLIP_ENA"),
    F("zclip_near_disable", "ZCLIP_NEAR_DISABLE"),
    F("zclip_far_disable", "ZCLIP_FAR_DISABLE"),
])
simple("PolygonControl", "PA_SU_SC_MODE_CNTL", [
    F("cull_front", "CULL_FRONT"),
    F("cull_back", "CULL_BACK"),
    F("front_face", "FACE", "FrontFace"),
    F("enable_polygon_mode", "POLY_MODE"),
    F("polygon_mode_front", "POLYMODE_FRONT_PTYPE", "PolygonMode"),
    F("polygon_mode_back", "POLYMODE_BACK_PTYPE", "PolygonMode"),
    F("enable_polygon_offset_front", "POLY_OFFSET_FRONT_ENABLE"),
    F("enable_polygon_offset_back", "POLY_OFFSET_BACK_ENABLE"),
    F("enable_polygon_offset_para", "POLY_OFFSET_PARA_ENABLE"),
    F("enable_window_offset", "VTX_WINDOW_OFFSET_ENABLE"),
    F("provoking_vtx_last", "PROVOKING_VTX_LAST", "ProvokingVtxLast"),
    F("persp_corr_dis", "PERSP_CORR_DIS"),
    F("multi_prim_ib_ena", "MULTI_PRIM_IB_ENA"),
])
simple("VsOutputControl", "PA_CL_VS_OUT_CNTL", [
    F("clip_distance_enable", ("CLIP_DIST_ENA_0", "CLIP_DIST_ENA_7")),
    F("cull_distance_enable", ("CULL_DIST_ENA_0", "CULL_DIST_ENA_7")),
    F("use_vtx_point_size", "USE_VTX_POINT_SIZE"),
    F("use_vtx_edge_flag", "USE_VTX_EDGE_FLAG"),
    F("use_vtx_render_target_idx", "USE_VTX_RENDER_TARGET_INDX"),
    F("use_vtx_viewport_idx", "USE_VTX_VIEWPORT_INDX"),
    F("use_vtx_kill_flag", "USE_VTX_KILL_FLAG"),
    F("vs_out_misc_enable", "VS_OUT_MISC_VEC_ENA"),
    F("vs_out_ccdist0_enable", "VS_OUT_CCDIST0_VEC_ENA"),
    F("vs_out_ccdist1_enable", "VS_OUT_CCDIST1_VEC_ENA"),
    F("vs_out_misc_side_bus_ena", "VS_OUT_MISC_SIDE_BUS_ENA"),
    F("use_vtx_gs_cut_flag", "USE_VTX_GS_CUT_FLAG"),
])
simple("ModeControl", "PA_SC_MODE_CNTL_0", [
    F("msaa_enable", "MSAA_ENABLE"),
    F("vport_scissor_enable", "VPORT_SCISSOR_ENABLE"),
    F("line_stripple_enable", "LINE_STIPPLE_ENABLE"),
    F("send_unlit_stiles_to_pkr", "SEND_UNLIT_STILES_TO_PKR"),
])
simple("ViewportControl", "PA_CL_VTE_CNTL", [
    F("xscale_enable", "VPORT_X_SCALE_ENA"),
    F("xoffset_enable", "VPORT_X_OFFSET_ENA"),
    F("yscale_enable", "VPORT_Y_SCALE_ENA"),
    F("yoffset_enable", "VPORT_Y_OFFSET_ENA"),
    F("zscale_enable", "VPORT_Z_SCALE_ENA"),
    F("zoffset_enable", "VPORT_Z_OFFSET_ENA"),
    F("xy_transformed", "VTX_XY_FMT"),
    F("z_transformed", "VTX_Z_FMT"),
    F("w_transformed", "VTX_W0_FMT"),
    F("perfcounter_ref", "PERFCOUNTER_REF"),
])
simple("AaConfig", "PA_SC_AA_CONFIG", [
    F("msaa_num_samples", "MSAA_NUM_SAMPLES"),
    F("aa_mask_centroid_dtmn", "AA_MASK_CENTROID_DTMN"),
    F("max_sample_dst", "MAX_SAMPLE_DIST"),
    F("msaa_exposed_samples", "MSAA_EXPOSED_SAMPLES"),
    F("detail_to_exposed_mode", "DETAIL_TO_EXPOSED_MODE"),
])
simple("ShaderStageEnable", "VGT_SHADER_STAGES_EN", [
    F("ls_en", "LS_EN"), F("hs_en", "HS_EN"), F("es_en", "ES_EN"),
    F("gs_en", "GS_EN"), F("vs_en", "VS_EN"), F("dynamic_hs", "DYNAMIC_HS"),
])
simple("GsInstances", "VGT_GS_INSTANCE_CNT", [
    E("enable", 0, 2), E("count", 2, 6),
])
simple("RingOffset", "VGT_GSVS_RING_OFFSET_1", [F("offset", "OFFSET")])
simple("GsOutPrimitiveType", "VGT_GS_OUT_PRIM_TYPE", [
    E("outprim_type", 0, 6, "GsOutputPrimitiveType"),
    E("outprim_type1", 6, 6, "GsOutputPrimitiveType"),
    E("outprim_type2", 12, 6, "GsOutputPrimitiveType"),
    E("outprim_type3", 18, 6, "GsOutputPrimitiveType"),
    E("reserved", 24, 3),
    E("unique_type_per_stream", 27, 1),
])
simple("GsMode", "VGT_GS_MODE", [
    F("mode", "MODE", "GsScenario"), F("cut_mode", "CUT_MODE"),
    F("gs_c_pack_en", "GS_C_PACK_EN"), F("es_passthru", "ES_PASSTHRU"),
    F("compute_mode", "COMPUTE_MODE"), F("fast_compute_mode", "FAST_COMPUTE_MODE"),
    F("element_info_en", "ELEMENT_INFO_EN"), F("partial_thd_at_eoi", "PARTIAL_THD_AT_EOI"),
    F("suppress_cuts", "SUPPRESS_CUTS"), F("es_write_optimize", "ES_WRITE_OPTIMIZE"),
    F("gs_write_optimize", "GS_WRITE_OPTIMIZE"), F("onchip", "ONCHIP"),
])
simple("GsOnchip", "VGT_GS_ONCHIP_CNTL", [
    F("es_verts_per_subgroup", "ES_VERTS_PER_SUBGRP"),
    F("gs_prims_per_subgroup", "GS_PRIMS_PER_SUBGRP"),
])
simple("StreamOutControl", "CP_STRMOUT_CNTL", [F("offset_update_done", "OFFSET_UPDATE_DONE")])
simple("StreamOutConfig", "VGT_STRMOUT_CONFIG", [
    F("streamout_0_en", "STREAMOUT_0_EN"), F("streamout_1_en", "STREAMOUT_1_EN"),
    F("streamout_2_en", "STREAMOUT_2_EN"), F("streamout_3_en", "STREAMOUT_3_EN"),
    F("rast_stream", "RAST_STREAM"), F("rast_stream_mask", "RAST_STREAM_MASK"),
    F("use_rast_stream_mask", "USE_RAST_STREAM_MASK"),
])
simple("StreamOutBufferConfig", "VGT_STRMOUT_BUFFER_CONFIG", [
    F("stream_0_buf_en", "STREAM_0_BUFFER_EN"), F("stream_1_buf_en", "STREAM_1_BUFFER_EN"),
    F("stream_2_buf_en", "STREAM_2_BUFFER_EN"), F("stream_3_buf_en", "STREAM_3_BUFFER_EN"),
])
simple("LsHsConfig", "VGT_LS_HS_CONFIG", [
    F("num_patches", "NUM_PATCHES"), F("hs_input_control_points", "HS_NUM_INPUT_CP"),
    F("hs_output_control_points", "HS_NUM_OUTPUT_CP"),
])
simple("TessellationConfig", "VGT_TF_PARAM", [
    F("type", "TYPE", "TessellationType"),
    F("partitioning", "PARTITIONING", "TessellationPartitioning"),
    F("topology", "TOPOLOGY", "TessellationTopology"),
])
simple("BlendControl", "CB_BLEND0_CONTROL", [
    F("color_src_factor", "COLOR_SRCBLEND", "BlendFactor"),
    F("color_func", "COLOR_COMB_FCN", "BlendFunc"),
    F("color_dst_factor", "COLOR_DESTBLEND", "BlendFactor"),
    F("alpha_src_factor", "ALPHA_SRCBLEND", "BlendFactor"),
    F("alpha_func", "ALPHA_COMB_FCN", "BlendFunc"),
    F("alpha_dst_factor", "ALPHA_DESTBLEND", "BlendFactor"),
    F("separate_alpha_blend", "SEPARATE_ALPHA_BLEND"),
    F("enable", "ENABLE"), F("disable_rop3", "DISABLE_ROP3"),
])
simple("ColorControl", "CB_COLOR_CONTROL", [
    E("disable_dual_quad", 0, 1), F("degamma_enable", "DEGAMMA_ENABLE"),
    F("mode", "MODE", "OperationMode"), F("rop3", "ROP3", "LogicOp"),
])
simple("DepthShaderControl", "DB_SHADER_CONTROL", [
    F("z_export_enable", "Z_EXPORT_ENABLE"),
    F("stencil_test_val_export_enable", "STENCIL_TEST_VAL_EXPORT_ENABLE"),
    F("stencil_op_val_export_enable", "STENCIL_OP_VAL_EXPORT_ENABLE"),
    F("z_order", "Z_ORDER", "ZOrder"), F("kill_enable", "KILL_ENABLE"),
    F("coverage_to_mask_enable", "COVERAGE_TO_MASK_ENABLE"),
    F("mask_export_enable", "MASK_EXPORT_ENABLE"),
    F("exec_on_hier_fail", "EXEC_ON_HIER_FAIL"), F("exec_on_noop", "EXEC_ON_NOOP"),
    F("alpha_to_mask_disable", "ALPHA_TO_MASK_DISABLE"),
    F("depth_before_shader", "DEPTH_BEFORE_SHADER"),
    F("conservative_z_export", "CONSERVATIVE_Z_EXPORT", "ConservativeDepth"),
])
simple("DepthControl", "DB_DEPTH_CONTROL", [
    F("stencil_enable", "STENCIL_ENABLE"), F("depth_enable", "Z_ENABLE"),
    F("depth_write_enable", "Z_WRITE_ENABLE"), F("depth_bounds_enable", "DEPTH_BOUNDS_ENABLE"),
    F("depth_func", "ZFUNC", "CompareFunc"), F("backface_enable", "BACKFACE_ENABLE"),
    F("stencil_ref_func", "STENCILFUNC", "CompareFunc"),
    F("stencil_bf_func", "STENCILFUNC_BF", "CompareFunc"),
    F("enable_color_writes_on_depth_fail", "ENABLE_COLOR_WRITES_ON_DEPTH_FAIL"),
    F("disable_color_writes_on_depth_pass", "DISABLE_COLOR_WRITES_ON_DEPTH_PASS"),
])
simple("StencilControl", "DB_STENCIL_CONTROL", [
    F("stencil_fail_front", "STENCILFAIL", "StencilFunc"),
    F("stencil_zpass_front", "STENCILZPASS", "StencilFunc"),
    F("stencil_zfail_front", "STENCILZFAIL", "StencilFunc"),
    F("stencil_fail_back", "STENCILFAIL_BF", "StencilFunc"),
    F("stencil_zpass_back", "STENCILZPASS_BF", "StencilFunc"),
    F("stencil_zfail_back", "STENCILZFAIL_BF", "StencilFunc"),
])
simple("DepthRenderControl", "DB_RENDER_CONTROL", [
    F("depth_clear_enable", "DEPTH_CLEAR_ENABLE"),
    F("stencil_clear_enable", "STENCIL_CLEAR_ENABLE"),
    F("depth_copy", "DEPTH_COPY"), F("stencil_copy", "STENCIL_COPY"),
    F("resummarize_enable", "RESUMMARIZE_ENABLE"),
    F("stencil_compress_disable", "STENCIL_COMPRESS_DISABLE"),
    F("depth_compress_disable", "DEPTH_COMPRESS_DISABLE"),
    F("copy_centroid", "COPY_CENTROID"),
    E("copy_sample", 8, 1), E("decompress_enable", 9, 1),
])
simple("DepthView", "DB_DEPTH_VIEW", [
    F("slice_start", "SLICE_START"), F("slice_max", "SLICE_MAX"),
    F("z_read_only", "Z_READ_ONLY"), F("stencil_read_only", "STENCIL_READ_ONLY"),
])
simple("DepthRenderOverride", "DB_RENDER_OVERRIDE", [
    F("force_hiz_enable", "FORCE_HIZ_ENABLE", "ForceEnable"),
    F("force_his_enable0", "FORCE_HIS_ENABLE0", "ForceEnable"),
    F("force_his_enable1", "FORCE_HIS_ENABLE1", "ForceEnable"),
    F("force_shader_z_order", "FORCE_SHADER_Z_ORDER"),
    F("fast_z_disable", "FAST_Z_DISABLE"), F("fast_stencil_disable", "FAST_STENCIL_DISABLE"),
    F("noop_cull_disable", "NOOP_CULL_DISABLE"), F("force_color_kill", "FORCE_COLOR_KILL"),
    F("force_z_read", "FORCE_Z_READ"), F("force_stencil_read", "FORCE_STENCIL_READ"),
    F("force_full_z_range", "FORCE_FULL_Z_RANGE", "ForceEnable"),
    F("force_qc_smask_conflict", "FORCE_QC_SMASK_CONFLICT"),
    F("disable_viewport_clamp", "DISABLE_VIEWPORT_CLAMP"),
    F("ignore_sc_zrange", "IGNORE_SC_ZRANGE"),
    F("disable_fully_covered", "DISABLE_FULLY_COVERED"),
    F("force_z_limit_summ", "FORCE_Z_LIMIT_SUMM", "ForceSumm"),
    F("max_tiles_in_dtt", "MAX_TILES_IN_DTT"),
    F("disable_tile_rate_tiles", "DISABLE_TILE_RATE_TILES"),
    F("force_z_dirty", "FORCE_Z_DIRTY"), F("force_stencil_dirty", "FORCE_STENCIL_DIRTY"),
    F("force_z_valid", "FORCE_Z_VALID"), F("force_stencil_valid", "FORCE_STENCIL_VALID"),
    F("preserve_compression", "PRESERVE_COMPRESSION"),
])
simple("Eqaa", "DB_EQAA", [
    E("max_anchor_samples", 0, 1), F("ps_iter_samples", "PS_ITER_SAMPLES"),
    F("mask_export_num_samples", "MASK_EXPORT_NUM_SAMPLES"),
    F("alpha_to_mask_num_samples", "ALPHA_TO_MASK_NUM_SAMPLES"),
    F("high_quality_intersections", "HIGH_QUALITY_INTERSECTIONS"),
    F("incoherent_eqaa_reads", "INCOHERENT_EQAA_READS"),
    F("interpolate_comp_z", "INTERPOLATE_COMP_Z"),
    F("interpolate_src_z", "INTERPOLATE_SRC_Z"),
    F("static_anchor_associations", "STATIC_ANCHOR_ASSOCIATIONS"),
    F("alpha_to_mask_eqaa_disable", "ALPHA_TO_MASK_EQAA_DISABLE"),
    F("overrasterization_amount", "OVERRASTERIZATION_AMOUNT"),
    F("enable_postz_overrasterization", "ENABLE_POSTZ_OVERRASTERIZATION"),
])

# Nested register blocks (the container path is relative to the header's namespace).
SPECS["ColorBuffer.pitch"] = {"regs": ["CB_COLOR0_PITCH"], "fields": [
    F("tile_max", "TILE_MAX"), F("fmask_tile_max", "FMASK_TILE_MAX")], "bits": 32}
SPECS["ColorBuffer.slice"] = {"regs": ["CB_COLOR0_SLICE"], "fields": [
    F("tile_max", "TILE_MAX")], "bits": 32}
SPECS["ColorBuffer.view"] = {"regs": ["CB_COLOR0_VIEW"], "fields": [
    F("slice_start", "SLICE_START"), F("slice_max", "SLICE_MAX")], "bits": 32}
SPECS["ColorBuffer.Color0Info"] = {"regs": ["CB_COLOR0_INFO"], "fields": [
    F("endian", "ENDIAN", "EndianSwap"), F("format", "FORMAT"),
    F("linear_general", "LINEAR_GENERAL"), F("number_type", "NUMBER_TYPE"),
    F("comp_swap", "COMP_SWAP", "SwapMode"), F("fast_clear", "FAST_CLEAR"),
    F("compression", "COMPRESSION"), F("blend_clamp", "BLEND_CLAMP"),
    F("blend_bypass", "BLEND_BYPASS"), F("simple_float", "SIMPLE_FLOAT"),
    F("round_mode", "ROUND_MODE", "RoundMode"), F("cmask_is_linear", "CMASK_IS_LINEAR"),
    F("blend_opt_dont_rd_dst", "BLEND_OPT_DONT_RD_DST"),
    F("blend_opt_discard_pixel", "BLEND_OPT_DISCARD_PIXEL"),
    F("fmask_compression_disable_ci", "FMASK_COMPRESSION_DISABLE"),
    E("fmask_compress_1frag_only", 27, 1), E("dcc_enable", 28, 1),
    E("cmask_addr_type", 29, 2), E("alt_tile_mode", 31, 1)], "bits": 32}
SPECS["ColorBuffer.Color0Attrib"] = {"regs": ["CB_COLOR0_ATTRIB"], "fields": [
    F("tile_mode_index", "TILE_MODE_INDEX", "TileMode"),
    F("fmask_tile_mode_index", "FMASK_TILE_MODE_INDEX"),
    F("fmask_bank_height", "FMASK_BANK_HEIGHT"),
    F("num_samples_log2", "NUM_SAMPLES"), F("num_fragments_log2", "NUM_FRAGMENTS"),
    F("force_dst_alpha_1", "FORCE_DST_ALPHA_1")], "bits": 32}
SPECS["ColorBuffer.cmask_slice"] = {"regs": ["CB_COLOR0_CMASK_SLICE"], "fields": [
    F("tile_max", "TILE_MAX")], "bits": 32}
SPECS["ColorBuffer.fmask_slice"] = {"regs": ["CB_COLOR0_FMASK_SLICE"], "fields": [
    E("tile_max", 0, 14)], "bits": 32}
SPECS["DepthBuffer.ZInfo"] = {"regs": ["DB_Z_INFO"], "fields": [
    F("format", "FORMAT", "ZFormat"), F("num_samples", "NUM_SAMPLES"),
    F("tile_split", "TILE_SPLIT"), F("tile_mode_index", "TILE_MODE_INDEX"),
    E("decompress_on_n_zplanes", 23, 4), F("allow_expclear", "ALLOW_EXPCLEAR"),
    F("read_size", "READ_SIZE"), F("tile_surface_enable", "TILE_SURFACE_ENABLE"),
    E("clear_disallowed", 30, 1), F("zrange_precision", "ZRANGE_PRECISION")], "bits": 32}
SPECS["DepthBuffer.stencil_info"] = {"regs": ["DB_STENCIL_INFO"], "fields": [
    F("format", "FORMAT", "StencilFormat")], "bits": 32}
SPECS["DepthBuffer.depth_size"] = {"regs": ["DB_DEPTH_SIZE"], "fields": [
    F("pitch_tile_max", "PITCH_TILE_MAX"), F("height_tile_max", "HEIGHT_TILE_MAX")], "bits": 32}
SPECS["DepthBuffer.depth_slice"] = {"regs": ["DB_DEPTH_SLICE"], "fields": [
    F("tile_max", "SLICE_TILE_MAX")], "bits": 32}
SPECS["ShaderProgram.settings"] = {"regs": ["SPI_SHADER_PGM_RSRC1_PS", "SPI_SHADER_PGM_RSRC2_PS"], "fields": [
    F("num_vgprs", "VGPRS"), F("num_sgprs", "SGPRS"), F("priority", "PRIORITY"),
    E("fp_round_mode32", 12, 2, "FpRoundMode"), E("fp_round_mode64", 14, 2, "FpRoundMode"),
    E("fp_denorm_mode32", 16, 2, "FpDenormMode"), E("fp_denorm_mode64", 18, 2, "FpDenormMode"),
    E("vgpr_comp_cnt", 24, 2), F("scratch_en", "SCRATCH_EN"),
    F("num_user_regs", "USER_SGPR"), F("oc_lds_en", "WAVE_CNT_EN")], "bits": 64}
SPECS["ComputeProgram.settings"] = {"regs": ["COMPUTE_PGM_RSRC1", "COMPUTE_PGM_RSRC2"], "fields": [
    F("num_vgprs", "VGPRS"), F("num_sgprs", "SGPRS"),
    E("fp_round_mode32", 12, 2, "FpRoundMode"), E("fp_round_mode64", 14, 2, "FpRoundMode"),
    E("fp_denorm_mode32", 16, 2, "FpDenormMode"), E("fp_denorm_mode64", 18, 2, "FpDenormMode"),
    F("scratch_en", "SCRATCH_EN"), F("num_user_regs", "USER_SGPR"),
    E("tgid_enable", 39, 3), F("lds_dwords", "LDS_SIZE")], "bits": 64}


# ---------------------------------------------------------------------------------------------
# Mesa database access
# ---------------------------------------------------------------------------------------------


MESA_GFX7_SHA256 = "22fdc2fa9ceb139b6c9ecdff4ed5e90d2b42f7c700ab4d18f3d742996b506af8"


class Mesa:
    def __init__(self, path: pathlib.Path):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != MESA_GFX7_SHA256:
            raise SystemExit(f"gen_gcn_tables: {path} is {digest}, expected {MESA_GFX7_SHA256} "
                             "(Mesa gfx7.json; update MESA_GFX7_SHA256 together with the README)")
        self.data = json.loads(path.read_text())
        self.types = self.data["register_types"]
        self.offsets = {}
        for entry in self.data["register_mappings"]:
            mp = entry.get("map", {})
            if mp.get("to") == "mm":
                self.offsets[entry["name"]] = mp["at"] // 4
            elif "at" in mp:
                self.offsets[entry["name"]] = mp["at"]

    def fields(self, reg: str):
        fields = {}
        for entry in self.types.get(reg, {}).get("fields", []):
            lo, hi = entry["bits"]
            fields[entry["name"]] = (lo, hi - lo + 1, entry.get("enum_ref"))
        return fields

    def field(self, reg: str, name: str):
        try:
            return self.fields(reg)[name]
        except KeyError:
            raise SystemExit(f"gen_gcn_tables: {reg} has no field {name}") from None


def layout(spec, mesa: Mesa):
    """Return [(abs_bit, width, name, type, comment)] for one container."""
    regs = spec["regs"]
    fields = mesa.fields(spec.get("type", regs[0]))
    out = []
    cursor = 0
    for f in spec["fields"]:
        off = None
        width = None
        if f.get("ext") is not None:
            off, width = f["ext"]
        else:
            src = f["src"]
            if isinstance(src, tuple):
                lo = mesa.field(regs[0], src[0])[0]
                hi_field = mesa.field(regs[0], src[1])
                width = hi_field[0] + hi_field[1] - lo
                off = lo
            elif src in fields:
                off, width, _ = fields[src]
            else:
                # Composite: look in every register; the absolute bit is 32*index + bit.
                for i, reg in enumerate(regs):
                    rf = mesa.fields(reg)
                    if src in rf:
                        b, w, _ = rf[src]
                        off, width = i * 32 + b, w
                        break
                if off is None:
                    raise SystemExit(
                        f"gen_gcn_tables: {f['name']}: {regs} has no {src}")
        if off < cursor:
            raise SystemExit(f"gen_gcn_tables: {f['name']} overlaps at bit {off}")
        out.append((off, width, f["name"], f["type"], f.get("comment")))
        cursor = off + width
    if cursor > spec["bits"]:
        raise SystemExit(f"gen_gcn_tables: {regs} fields exceed {spec['bits']} bits")
    return out


def field_block(spec, mesa: Mesa) -> list[str]:
    lines = []
    cursor = 0
    for off, width, name, ctype, comment in layout(spec, mesa):
        if off > cursor:
            lines.append(f"    u32 : {off - cursor};")
        note = f" // {comment}" if comment else ""
        lines.append(f"    {ctype} {name} : {width};{note}")
        cursor = off + width
    if cursor < spec["bits"]:
        lines.append(f"    u32 : {spec['bits'] - cursor};")
    return lines


def emit_macros(mesa: Mesa) -> str:
    out = [
        "// SPDX-FileCopyrightText: Copyright 2026 bbport contributors",
        "// SPDX-License-Identifier: GPL-2.0-or-later",
        "// generated from Mesa src/amd/registers/gfx7.json (MIT) by tools/gen_gcn_tables.py;",
        "// do not edit.  PS4/Liverpool extensions are marked in the generator.",
        "#pragma once",
        "",
    ]
    for name, spec in SPECS.items():
        macro = "GCN_FIELDS_" + name.replace(".", "_")
        out.append(f"// {name}: {', '.join(spec['regs'])}")
        out.append(f"#define {macro} \\")
        block = field_block(spec, mesa)
        for i, line in enumerate(block):
            out.append(line + (" \\" if i + 1 < len(block) else ""))
        out.append("")
    return "\n".join(out) + "\n"


def emit_checks(mesa: Mesa) -> str:
    out = [
        "// SPDX-FileCopyrightText: Copyright 2026 bbport contributors",
        "// SPDX-License-Identifier: GPL-2.0-or-later",
        "// generated from Mesa src/amd/registers/gfx7.json by tools/gen_gcn_tables.py; do not edit.",
        "// static_asserts: the size of every generated block and the word offset of every",
        "// top-level register against the Mesa gfx7 database.",
        "#pragma once",
        "",
        "#include <bit>",
        "#include <cstddef>",
        "#include <type_traits>",
        "",
        "namespace Gcn::GeneratedCheck {",
        "",
    ]
    for name, spec in SPECS.items():
        if "." in name:
            continue
        ctype = name
        size = spec["bits"] // 8
        out.append(f"static_assert(sizeof({ctype}) == {size});")
        out.append("")
    # Top-level register offsets in the command processor's file.
    regs = [
        ("depth_render_control", "DB_RENDER_CONTROL"),
        ("depth_view", "DB_DEPTH_VIEW"),
        ("depth_render_override", "DB_RENDER_OVERRIDE"),
        ("depth_htile_data_base", "DB_HTILE_DATA_BASE"),
        ("screen_scissor", "PA_SC_SCREEN_SCISSOR_TL"),
        ("depth_buffer", "DB_Z_INFO"),
        ("ta_bc_base", "TA_BC_BASE_ADDR"),
        ("window_offset", "PA_SC_WINDOW_OFFSET"),
        ("window_scissor", "PA_SC_WINDOW_SCISSOR_TL"),
        ("color_target_mask", "CB_TARGET_MASK"),
        ("color_shader_mask", "CB_SHADER_MASK"),
        ("generic_scissor", "PA_SC_GENERIC_SCISSOR_TL"),
        ("index_offset", "VGT_INDX_OFFSET"),
        ("blend_constants", "CB_BLEND_RED"),
        ("stencil_control", "DB_STENCIL_CONTROL"),
        ("ps_inputs", "SPI_PS_INPUT_CNTL_0"),
        ("vs_output_config", "SPI_VS_OUT_CONFIG"),
        ("ps_input_ena", "SPI_PS_INPUT_ENA"),
        ("barycentric_control", "SPI_BARYC_CNTL"),
        ("shader_pos_format", "SPI_SHADER_POS_FORMAT"),
        ("color_export_format", "SPI_SHADER_COL_FORMAT"),
        ("blend_control", "CB_BLEND0_CONTROL"),
        ("index_base_address", "VGT_DMA_BASE_HI"),
        ("depth_control", "DB_DEPTH_CONTROL"),
        ("color_control", "CB_COLOR_CONTROL"),
        ("depth_shader_control", "DB_SHADER_CONTROL"),
        ("clipper_control", "PA_CL_CLIP_CNTL"),
        ("polygon_control", "PA_SU_SC_MODE_CNTL"),
        ("viewport_control", "PA_CL_VTE_CNTL"),
        ("vs_output_control", "PA_CL_VS_OUT_CNTL"),
        ("vgt_gs_mode", "VGT_GS_MODE"),
        ("vgt_gs_onchip_control", "VGT_GS_ONCHIP_CNTL"),
        ("mode_control", "PA_SC_MODE_CNTL_0"),
        ("vgt_gs_out_prim_type", "VGT_GS_OUT_PRIM_TYPE"),
        ("index_buffer_type", "VGT_DMA_INDEX_TYPE"),
        ("stage_enable", "VGT_SHADER_STAGES_EN"),
        ("ls_hs_config", "VGT_LS_HS_CONFIG"),
        ("tess_config", "VGT_TF_PARAM"),
        ("vgt_gs_instance_cnt", "VGT_GS_INSTANCE_CNT"),
        ("vgt_strmout_config", "VGT_STRMOUT_CONFIG"),
        ("vgt_strmout_buffer_config", "VGT_STRMOUT_BUFFER_CONFIG"),
        ("aa_config", "PA_SC_AA_CONFIG"),
        ("color_buffers", "CB_COLOR0_BASE"),
    ]
    out.append("// Word offsets of the registers the Regs union names.")
    for member, reg in regs:
        if reg not in mesa.offsets:
            continue
        out.append(
            f"static_assert(offsetof(Gcn::Regs, {member}) == "
            f"Gcn::CompactRegIndex({mesa.offsets[reg]}) * sizeof(u32));")
    out.append("")
    out.append("} // namespace Gcn::GeneratedCheck")
    return "\n".join(out) + "\n"


def check_old(mesa: Mesa) -> int:
    """Validate the checked-in generated headers against SPECS and the Mesa database.

    This is the compatibility contract: the game was compiled against these bit positions.
    Trailing padding is allowed to grow (bitfield allocation units), a moved field is not.
    The macro definitions in regs_gfx7.inc carry the layout; the regs_*.h headers must use
    them for every container they define.
    """
    bad = 0
    macros = (GCN / "regs_gfx7.inc").read_text()
    generated = {h: (GCN / h).read_text() for h in
                 ("regs_targets.h", "regs_raster.h", "regs_geometry.h", "regs_shader.h")}
    for name, spec in SPECS.items():
        macro = "GCN_FIELDS_" + name.replace(".", "_")
        m = re.search(r"#define " + re.escape(macro) + r"\b.*?\n\n", macros, re.S)
        if not m:
            print(f"check-old: {macro} is not defined")
            bad += 1
            continue
        block = m.group(0)
        macro_line = re.compile(
            r"^\s*(?:u8|u16|u32|u64|s8|s16|s32|s64|float|double|"
            r"[A-Z][A-Za-z0-9_]*)\s+([A-Za-z_]\w*)?\s*:\s*(\d+);")
        pos = 0
        macro_fields = {}
        for line in block.split("\n"):
            mm = macro_line.match(line.rstrip(" \\"))
            if not mm:
                continue
            width = int(mm.group(2))
            if mm.group(1):
                macro_fields[mm.group(1)] = (pos, width)
            pos += width
        for off, width, field, _, _ in layout(spec, mesa):
            if macro_fields.get(field) != (off, width):
                print(f"check-old: {macro}.{field}: macro {macro_fields.get(field)}, "
                      f"expected {(off, width)}")
                bad += 1
        if pos != spec["bits"]:
            print(f"check-old: {macro}: macro is {pos} bits, block is {spec['bits']}")
            bad += 1
        outer = name.split(".")[0]
        text = next((t for t in generated.values() if re.search(r"\b" + outer + r"\b", t)), None)
        if text is None or not re.search(r"\b" + re.escape(macro) + r"\b", text):
            print(f"check-old: {macro} is not used by any generated header")
            bad += 1
    print(f"check-old: {'ok' if bad == 0 else f'{bad} mismatches'}")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesa", type=pathlib.Path, default=pathlib.Path(
        "/tmp/opencode/amd-src/gfx7.json"))
    ap.add_argument("--aco", type=pathlib.Path, default=pathlib.Path(
        "/tmp/opencode/mesa-src/src/amd/compiler/aco_opcodes.py"))
    ap.add_argument("--write", action="store_true", help="write the generated files")
    ap.add_argument("--isa", action="store_true", help="also generate isa_table.inc")
    ap.add_argument("--check-old", action="store_true",
                    help="validate the checked-in headers against SPECS and Mesa")
    args = ap.parse_args()

    mesa = Mesa(args.mesa)
    if args.check_old:
        return 1 if check_old(mesa) else 0
    macros = emit_macros(mesa)
    checks = emit_checks(mesa)
    if args.write:
        (GCN / "regs_gfx7.inc").write_text(macros)
        (GCN / "regs_gfx7_check.h").write_text(checks)
        print(f"wrote {GCN / 'regs_gfx7.inc'} ({len(macros.splitlines())} lines)")
        print(f"wrote {GCN / 'regs_gfx7_check.h'} ({len(checks.splitlines())} lines)")
    else:
        sys.stdout.write(macros)

    if args.isa:
        gen_isa(args.aco)
    return 0


# ---------------------------------------------------------------------------------------------
# ISA table
# ---------------------------------------------------------------------------------------------

ACO_SHA256 = "27278b88f096658321a2631e873aed9b28b8355e9db04b87798f483194765b49"


def load_aco(path: pathlib.Path):
    """Load Mesa ACO's opcode database (src/amd/compiler/aco_opcodes.py, MIT).

    The file builds the `instructions` dictionary at import time; it is data, not a
    generator, but its VOPC/VOPP tables are produced by loops, so evaluating it is
    simpler and less error-prone than parsing Python control flow.  The pinned hash
    keeps an accidental source update from silently changing the translator's table.
    """
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != ACO_SHA256:
        raise SystemExit(f"gen_gcn_tables: {path} is {digest}, expected {ACO_SHA256} "
                         "(Mesa mesa-25.1.5; update ACO_SHA256 together with the README)")
    spec = importlib.util.spec_from_file_location("bbport_aco_opcodes", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"gen_gcn_tables: cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.instructions


# ACO calls SMRD "SMEM"; bine keeps the hardware name.
ACO_ENCODING = {"SMEM": "SMRD"}
ACO_FORMATS = {"SOP2", "SOPK", "SOP1", "SOPC", "SOPP", "SMRD", "DS", "MUBUF", "MTBUF", "MIMG",
               "EXP", "VINTRP", "VOP1", "VOP2", "VOPC", "VOP3", "VOP3P"}


class Aco:
    """Mesa ACO's GFX7 opcode numbers by (encoding, name) and (encoding, number)."""

    def __init__(self, path: pathlib.Path):
        instructions = load_aco(path)
        self.by_name = {}
        self.by_num = {}
        self.not_gfx7 = {}
        for name, inst in instructions.items():
            encoding = ACO_ENCODING.get(inst.format.name, inst.format.name)
            if encoding not in ACO_FORMATS:
                continue
            number = inst.op.gfx7
            if number < 0:
                self.not_gfx7.setdefault((encoding, name), name)
                continue
            key = (encoding, name)
            previous = self.by_name.get(key)
            if previous is not None and previous[0] != number:
                raise SystemExit(f"gen_gcn_tables: ACO has two numbers for {encoding} {name}: "
                                 f"{previous[0]:#x} and {number:#x}")
            self.by_name[key] = (number, name)
            self.by_num.setdefault((encoding, number), []).append(name)

    def by_number(self, encoding: str, number: int):
        names = self.by_num.get((encoding, number))
        return names[0] if names else None


def aco_name_variants(name: str, encoding: str):
    """Bine's mnemonic and the ACO spelling of the same opcode.

    Bine kept the GCN3 assembler names: comparisons use T/NE where ACO (and the
    hardware tables) say TRU/LG, and VOP3 forms of VOP1/VOP2 opcodes carry no
    suffix while ACO writes `_e64`.
    """
    base = name.lower()
    variants = [base]
    if encoding == "VOP3":
        variants += [base + "_e64", base + "_e32"]
    for variant in list(variants):
        variants.append(variant.replace("v_cmp_ne_", "v_cmp_lg_", 1))
        variants.append(variant.replace("v_cmpx_ne_", "v_cmpx_lg_", 1))
        variants.append(variant.replace("v_cmp_t_", "v_cmp_tru_", 1))
        variants.append(variant.replace("v_cmpx_t_", "v_cmpx_tru_", 1))
    return dict.fromkeys(variants)


# ACO's names for bine's GCN3 assembler aliases: the hardware encoding is the same.
ACO_ALIASES = {
    ("VOP2", "V_ADD_I32"): "v_add_co_u32",
    ("VOP2", "V_SUB_I32"): "v_sub_co_u32",
    ("VOP2", "V_SUBREV_I32"): "v_subrev_co_u32",
    ("VOP2", "V_ADDC_U32"): "v_addc_co_u32",
    ("VOP2", "V_SUBB_U32"): "v_subb_co_u32",
    ("VOP2", "V_SUBBREV_U32"): "v_subbrev_co_u32",
    ("VOP3", "V_QSAD_U8"): "v_qsad_pk_u16_u8",
    ("VOP3", "V_MQSAD_U8"): "v_mqsad_pk_u16_u8",
    ("MUBUF", "BUFFER_WBINVL1_SC"): "buffer_wbinvl1_vol",
}


def confirm_opcode(aco: Aco, encoding: str, number: int, name: str):
    """How ACO knows this number: by its name (or an explicit alias), or not on GFX7."""
    alias = ACO_ALIASES.get((encoding, name))
    if alias is not None and (encoding, alias) not in aco.by_name and \
            (encoding, alias) not in aco.not_gfx7:
        raise SystemExit(f"gen_gcn_tables: alias {alias} for {encoding} {name} is not in Mesa ACO")
    variants = list(aco_name_variants(name, encoding))
    if alias is not None:
        variants.append(alias)
    not_gfx7 = None
    for variant in variants:
        hit = aco.by_name.get((encoding, variant))
        if hit is not None:
            if hit[0] == number:
                return ("alias" if variant == alias else "name"), hit[1]
            raise SystemExit(f"gen_gcn_tables: {name}: Mesa ACO GFX7 {hit[0]:#x} != {number:#x}")
        if (encoding, variant) in aco.not_gfx7:
            not_gfx7 = variant
    if not_gfx7 is not None:
        return "not-gfx7", not_gfx7
    return "absent", ""


def confirm_form(aco: Aco, encoding: str, number: int):
    """The ACO name behind a GCN_FORM number, if ACO defines the form for GFX7."""
    if encoding == "VOP3":
        if number < 248:
            key = ("VOPC", number)
        elif 256 <= number < 316:
            key = ("VOP2", number - 256)
        elif 384 <= number < 470:
            key = ("VOP1", number - 384)
        else:
            key = ("VOP3", number)
    elif encoding == "SMRD":
        key = ("SMRD", number)
    else:
        key = (encoding, number)
    return aco.by_number(*key)


def gen_isa(aco_path: pathlib.Path):
    """Re-emit the translator's instruction table with Mesa ACO's GFX7 opcode numbers.

    The class/category/type columns are bine's translator policy (they are not in the
    vendor data); the opcode numbers are looked up in ACO's GFX7 column.  A number that
    disagrees with ACO is an error.  Instructions ACO does not define for GFX7 (VI/PS4
    extensions, later-generation encodings) keep their old number and are marked
    decode-only; their number is not an ACO GFX7 number.
    """
    legacy = (GCN / "isa_table.inc").read_text()
    ops = []
    forms = []
    for line in legacy.splitlines():
        m = re.match(r"GCN_OP\((\w+),\s*(\d+),\s*(\w+),(.*)\)", line)
        if m:
            ops.append((m.group(1), int(m.group(2)), m.group(3), m.group(4)))
            continue
        m = re.match(r"GCN_FORM\((\w+),\s*(\d+),(.*)\)", line)
        if m:
            forms.append((m.group(1), int(m.group(2)), m.group(3)))
    aco = Aco(aco_path)
    out = [
        "// SPDX-License-Identifier: GPL-2.0-or-later",
        "// generated from Mesa src/amd/compiler/aco_opcodes.py (MIT, tag mesa-25.1.5)",
        "// by tools/gen_gcn_tables.py; do not edit.",
        "// GCN_OP(encoding, opcode number, name, class, category, sources, destinations,",
        "//        source type, destination type): the GCN3 instructions the translator knows.",
        "// Names and formats are bine's unified translator table; numbers are checked against",
        "// Mesa ACO's GFX7 opcode column.  Instructions ACO defines only on later hardware keep",
        "// their previous number and say so (decode-only).",
    ]
    counts = {"name": 0, "alias": 0, "not-gfx7": 0, "absent": 0}
    seen = set()
    for enc, num, name, fmt in ops:
        if (enc, name) in seen:
            raise SystemExit(f"gen_gcn_tables: duplicate opcode {enc} {name}")
        seen.add((enc, name))
        how, aco_name = confirm_opcode(aco, enc, num, name)
        counts[how] += 1
        if how == "name":
            note = ""
        elif how == "alias":
            note = f" // ACO: {aco_name}"
        elif how == "not-gfx7":
            note = " // not a GFX7 opcode in Mesa ACO (kept for compatibility)"
        else:
            note = " // not in Mesa ACO (kept for compatibility)"
        out.append(f"GCN_OP({enc}, {num}, {name},{fmt}){note}")
    seen = {}
    form_counts = {"aco": 0, "kept": 0}
    for enc, num, fmt in forms:
        key = (enc, num)
        if key in seen:
            if seen[key] != fmt:
                raise SystemExit(f"gen_gcn_tables: conflicting forms for {enc} {num}")
            continue
        seen[key] = fmt
        aco_name = confirm_form(aco, enc, num)
        if aco_name is None:
            form_counts["kept"] += 1
            note = " // not a GFX7 form in Mesa ACO (kept for compatibility)"
        else:
            form_counts["aco"] += 1
            note = ""
        out.append(f"GCN_FORM({enc}, {num},{fmt}){note}")
    (GCN / "isa_table.inc").write_text("\n".join(out) + "\n")
    print(f"wrote {GCN / 'isa_table.inc'} ({len(ops)} ops, {len(seen)} forms): "
          f"opcodes by ACO name {counts['name']}, aliases {counts['alias']}, "
          f"not GFX7 {counts['not-gfx7']}, absent {counts['absent']}; "
          f"forms by ACO {form_counts['aco']}, kept {form_counts['kept']}")


if __name__ == "__main__":
    sys.exit(main())
