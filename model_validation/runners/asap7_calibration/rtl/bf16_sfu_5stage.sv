// Five-stage II=1 BF16 SFU: decode -> LUT -> multiply -> add -> scale/output.
// Numerical behavior is identical to the three/four-stage variants.
module bf16_sfu_5stage (
    input  logic clk,
    input  logic rst_n,
    input  logic in_valid,
    input  logic [1:0] op,
    input  logic [15:0] x,
    output logic [15:0] y,
    output logic out_valid
);
    localparam OP_EXP = 0, OP_RECIP = 1, OP_RSQRT = 2;
    localparam SP_NONE = 0, SP_NAN = 1, SP_ZERO = 2, SP_INF = 3;

    function automatic [15:0] small_uint_bf16(
        input logic [15:0] value, input integer fractional_bits
    );
        integer i, msb, exponent;
        logic [15:0] normalized;
        begin
            msb = 0;
            for (i = 0; i < 16; i = i + 1)
                if (value[i]) msb = i;
            normalized = value << (7 - msb);
            exponent = msb + 127 - fractional_bits;
            small_uint_bf16 = (value == 0) ? 16'h0000 :
                {1'b0, exponent[7:0], normalized[6:0]};
        end
    endfunction

    function automatic [15:0] scale_pow2(
        input logic [15:0] value, input integer scale
    );
        integer adjusted;
        begin
            adjusted = value[14:7] + scale;
            if (value[14:7] == 0) scale_pow2 = value;
            else if (adjusted >= 255) scale_pow2 = {value[15], 8'hff, 7'b0};
            else if (adjusted <= 0) scale_pow2 = {value[15], 15'b0};
            else scale_pow2 = {value[15], adjusted[7:0], value[6:0]};
        end
    endfunction

    // Stage 1: operation decode, index/fraction generation and special handling.
    logic [1:0] op_s1;
    logic [7:0] index_s1;
    logic [15:0] frac_s1;
    logic signed [15:0] scale_s1;
    logic sign_s1;
    logic [1:0] special_s1;
    logic valid_s1;

    integer effective_exp, input_exp, fixed_magnitude, fixed_value, fixed_clamped;
    integer shift, msb, index, scale;
    logic [7:0] significand, normalized;
    logic [15:0] frac;
    logic sign;
    logic [1:0] special;
    logic odd;

    always_comb begin
        effective_exp = (x[14:7] == 0) ? 1 : x[14:7];
        significand = {(x[14:7] != 0), x[6:0]};
        input_exp = effective_exp - 127;
        normalized = significand;
        msb = 0;
        if (x[14:7] == 0) begin
            for (int j = 0; j < 8; j = j + 1)
                if (significand[j]) msb = j;
            normalized = significand << (7 - msb);
            input_exp = msb - 133;
        end
        shift = effective_exp - 126;
        if (effective_exp > 132) fixed_magnitude = 32767;
        else if (shift >= 0) fixed_magnitude = significand << shift;
        else if (-shift >= 16) fixed_magnitude = 0;
        else fixed_magnitude = significand >> (-shift);
        fixed_value = x[15] ? -fixed_magnitude : fixed_magnitude;
        fixed_clamped = fixed_value + 8192;
        if (fixed_clamped < 0) fixed_clamped = 0;
        if (fixed_clamped > 16320) fixed_clamped = 16320;

        frac = 0; sign = 0; special = SP_NONE; index = 0; scale = 0; odd = 0;
        if ((x[14:7] == 8'hff) && (x[6:0] != 0)) begin
            special = SP_NAN;
        end else begin
            case (op)
                OP_EXP: begin
                    if (x[14:7] == 8'hff) special = x[15] ? SP_ZERO : SP_INF;
                    else begin
                        index = fixed_clamped >> 6;
                        frac = small_uint_bf16(fixed_clamped & 63, 6);
                    end
                end
                OP_RECIP: begin
                    sign = x[15];
                    if (x[14:7] == 8'hff) special = SP_ZERO;
                    else if (x[14:0] == 0) special = SP_INF;
                    else begin
                        index = (normalized - 128) >> 1;
                        scale = -input_exp;
                        frac = small_uint_bf16(normalized & 1, 1);
                    end
                end
                OP_RSQRT: begin
                    sign = x[15];
                    if (x[14:0] == 0) special = SP_INF;
                    else if (x[15]) special = SP_NAN;
                    else if (x[14:7] == 8'hff) special = SP_ZERO;
                    else begin
                        odd = input_exp & 1;
                        if (odd) begin
                            index = ((normalized << 1) - 256) >> 2;
                            frac = small_uint_bf16(normalized & 3, 2);
                            input_exp = input_exp - 1;
                        end else begin
                            index = (normalized - 128) >> 1;
                            frac = small_uint_bf16(normalized & 1, 1);
                        end
                        scale = -(input_exp / 2);
                    end
                end
                default: special = SP_NAN;
            endcase
        end
    end

    // Stage 2: LUT read, with no floating-point arithmetic in this stage.
    logic [15:0] base_s2, delta_s2, frac_s2;
    logic signed [15:0] scale_s2;
    logic sign_s2;
    logic [1:0] special_s2;
    logic valid_s2;
    logic [31:0] lut_value;
    always_comb begin
        case (op_s1)
            OP_EXP: lut_value = sfu_exp_lut(index_s1);
            OP_RECIP: lut_value = sfu_recip_lut(index_s1[5:0]);
            OP_RSQRT: begin
                // The index MSB selects the odd table only when it is not an endpoint.
                // A dedicated mode bit avoids inferring parity from the address.
                lut_value = op_parity_s1 ? sfu_rsqrt_odd_lut(index_s1[6:0])
                                         : sfu_rsqrt_even_lut(index_s1[6:0]);
            end
            default: lut_value = 0;
        endcase
    end

    logic op_parity_s1, op_parity_s2;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            valid_s1 <= 0;
            valid_s2 <= 0;
        end else begin
            valid_s1 <= in_valid;
            valid_s2 <= valid_s1;
        end
        if (in_valid) begin
            op_s1 <= op;
            op_parity_s1 <= odd;
            index_s1 <= index;
            frac_s1 <= frac;
            scale_s1 <= scale;
            sign_s1 <= sign;
            special_s1 <= special;
        end
        if (valid_s1) begin
            base_s2 <= lut_value[31:16];
            delta_s2 <= lut_value[15:0];
            frac_s2 <= frac_s1;
            scale_s2 <= scale_s1;
            sign_s2 <= sign_s1;
            special_s2 <= special_s1;
            op_parity_s2 <= op_parity_s1;
        end
    end

    // Stage 3: interpolation multiply.
    logic [15:0] base_s3, product_s3;
    logic signed [15:0] scale_s3;
    logic sign_s3;
    logic [1:0] special_s3;
    logic valid_s3;
    logic [15:0] product_comb;
    bf16_mul_comb interpolate_mul (.a(delta_s2), .b(frac_s2), .y(product_comb));
    always_ff @(posedge clk) begin
        if (!rst_n) valid_s3 <= 0;
        else valid_s3 <= valid_s2;
        if (valid_s2) begin
            base_s3 <= base_s2;
            product_s3 <= product_comb;
            scale_s3 <= scale_s2;
            sign_s3 <= sign_s2;
            special_s3 <= special_s2;
        end
    end

    // Stage 4 registers the interpolation sum before exponent scaling.
    logic [15:0] sum_comb, sum_s4;
    logic signed [15:0] scale_s4;
    logic sign_s4;
    logic [1:0] special_s4;
    logic valid_s4;
    bf16_add_comb interpolate_add (.a(base_s3), .b(product_s3), .y(sum_comb));
    always_ff @(posedge clk) begin
        if (!rst_n) valid_s4 <= 0;
        else valid_s4 <= valid_s3;
        if (valid_s3) begin
            sum_s4 <= sum_comb;
            scale_s4 <= scale_s3;
            sign_s4 <= sign_s3;
            special_s4 <= special_s3;
        end
    end

    // Stage 5 contains only scaling and special-value/output selection.
    logic [15:0] scaled_comb;
    always_comb scaled_comb = scale_pow2(sum_s4, scale_s4);
    always_ff @(posedge clk) begin
        if (!rst_n) out_valid <= 0;
        else out_valid <= valid_s4;
        if (valid_s4) begin
            case (special_s4)
                SP_NAN: y <= 16'h7fc0;
                SP_ZERO: y <= {sign_s4, 15'b0};
                SP_INF: y <= {sign_s4, 8'hff, 7'b0};
                default: y <= {sign_s4, scaled_comb[14:0]};
            endcase
        end
    end

`include "bf16_sfu_luts.svh"
endmodule
