read_liberty {/home/yunhao.ma/ISA/simulator/JSA/model_validation/evidence/asap7/fp_operators/bf16_div_1cycle/asap7_R_TT_nldm.lib}
read_verilog {/home/yunhao.ma/ISA/simulator/JSA/model_validation/evidence/asap7/fp_operators/bf16_div_1cycle/netlist.v}
link_design bf16_div_1cycle
create_clock -name clk -period 2000.000000 [get_ports clk]
set_input_delay 0.0 -clock clk [get_ports {a b}]
set_output_delay 0.0 -clock clk [all_outputs]
set_driving_cell -lib_cell BUFx2_ASAP7_75t_R [get_ports {a b}]
set_load 3.898 [all_outputs]
check_setup
report_checks -path_delay max -format full -group_path_count 1 -endpoint_path_count 1 -digits 6 > {/home/yunhao.ma/ISA/simulator/JSA/model_validation/evidence/asap7/fp_operators/bf16_div_1cycle/checks.rpt}
report_wns -digits 6 > {/home/yunhao.ma/ISA/simulator/JSA/model_validation/evidence/asap7/fp_operators/bf16_div_1cycle/wns.rpt}
report_tns -digits 6 > {/home/yunhao.ma/ISA/simulator/JSA/model_validation/evidence/asap7/fp_operators/bf16_div_1cycle/tns.rpt}
