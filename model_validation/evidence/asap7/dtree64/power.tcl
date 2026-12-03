read_liberty {/home/yunhao.ma/ISA/simulator/JSA/model_validation/evidence/asap7/dtree64/asap7_R_TT_nldm.lib}
read_verilog {/home/yunhao.ma/ISA/simulator/JSA/model_validation/evidence/asap7/dtree64/netlist.v}
link_design bf16_dtree64
create_clock -name clk -period 2000.000000 [get_ports clk]
set_input_delay 0.0 -clock clk [get_ports {rst_n in_valid a b}]
set_output_delay 0.0 -clock clk [all_outputs]
set_driving_cell -lib_cell BUFx2_ASAP7_75t_R [get_ports {rst_n in_valid a b}]
set_load 3.898 [all_outputs]
report_power -digits 9 > {/home/yunhao.ma/ISA/simulator/JSA/model_validation/evidence/asap7/dtree64/power.rpt}
