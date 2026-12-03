read_liberty {/home/yunhao.ma/ISA/simulator/JSA/model_validation/evidence/asap7/fp_operators/bf16_add_comb/asap7_R_TT_nldm.lib}
read_verilog {/home/yunhao.ma/ISA/simulator/JSA/model_validation/evidence/asap7/fp_operators/bf16_add_comb/netlist.v}
link_design bf16_add_comb
create_clock -name vclk -period 2000.000000
set_input_delay 0.0 -clock vclk [all_inputs]
set_output_delay 0.0 -clock vclk [all_outputs]
set_driving_cell -lib_cell BUFx2_ASAP7_75t_R [all_inputs]
set_load 3.898 [all_outputs]
check_setup
report_checks -path_delay max -format full -group_path_count 1 -endpoint_path_count 1 -digits 6 > {/home/yunhao.ma/ISA/simulator/JSA/model_validation/evidence/asap7/fp_operators/bf16_add_comb/checks.rpt}
report_wns -digits 6 > {/home/yunhao.ma/ISA/simulator/JSA/model_validation/evidence/asap7/fp_operators/bf16_add_comb/wns.rpt}
report_tns -digits 6 > {/home/yunhao.ma/ISA/simulator/JSA/model_validation/evidence/asap7/fp_operators/bf16_add_comb/tns.rpt}
