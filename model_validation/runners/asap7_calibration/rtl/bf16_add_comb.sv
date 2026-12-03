// Combinational IEEE-style BF16 addition with round-to-nearest-even.
module bf16_add_comb (
    input  logic [15:0] a,
    input  logic [15:0] b,
    output logic [15:0] y
);
    logic [7:0] exp_a, exp_b, sig_a, sig_b;
    logic [7:0] large_exp, small_value_exp, large_sig, small_value_sig;
    logic large_sign, result_sign;
    logic [10:0] large_value, small_value, work;
    logic [11:0] sum;
    logic [8:0] rounded;
    integer exponent, shift, i;
    logic round_up;

    function automatic [10:0] right_sticky(input [10:0] value, input integer amount);
        logic [10:0] result;
        logic [10:0] mask;
        begin
            if (amount == 0) begin
                result = value;
            end else if (amount >= 11) begin
                result = {10'b0, |value};
            end else begin
                mask = (11'b1 << amount) - 1;
                result = value >> amount;
                result[0] = result[0] | (|(value & mask));
            end
            right_sticky = result;
        end
    endfunction

    always_comb begin
        exp_a = (a[14:7] == 0) ? 1 : a[14:7];
        exp_b = (b[14:7] == 0) ? 1 : b[14:7];
        sig_a = {(a[14:7] != 0), a[6:0]};
        sig_b = {(b[14:7] != 0), b[6:0]};
        large_exp = 0; small_value_exp = 0; large_sig = 0; small_value_sig = 0;
        large_sign = 0; result_sign = 0;
        large_value = 0; small_value = 0; work = 0; sum = 0; rounded = 0;
        exponent = 0; shift = 0; round_up = 0; i = 0;

        if (((a[14:7] == 8'hff) && (a[6:0] != 0)) ||
            ((b[14:7] == 8'hff) && (b[6:0] != 0)) ||
            ((a[14:0] == 15'h7f80) && (b[14:0] == 15'h7f80) && (a[15] != b[15]))) begin
            y = 16'h7fc0;
        end else if (a[14:7] == 8'hff) begin
            y = a;
        end else if (b[14:7] == 8'hff) begin
            y = b;
        end else if ((a[14:0] == 0) && (b[14:0] == 0)) begin
            y = {a[15] & b[15], 15'b0};
        end else if (a[14:0] == 0) begin
            y = b;
        end else if (b[14:0] == 0) begin
            y = a;
        end else begin
            if ((exp_a > exp_b) || ((exp_a == exp_b) && (sig_a >= sig_b))) begin
                large_exp = exp_a; large_sig = sig_a; large_sign = a[15];
                small_value_exp = exp_b; small_value_sig = sig_b;
            end else begin
                large_exp = exp_b; large_sig = sig_b; large_sign = b[15];
                small_value_exp = exp_a; small_value_sig = sig_a;
            end
            result_sign = large_sign;
            exponent = large_exp;
            large_value = {large_sig, 3'b0};
            small_value = right_sticky({small_value_sig, 3'b0}, large_exp - small_value_exp);

            if (a[15] == b[15]) begin
                sum = large_value + small_value;
                if (sum[11]) begin
                    work = sum[11:1];
                    work[0] = work[0] | sum[0];
                    exponent = exponent + 1;
                end else begin
                    work = sum[10:0];
                end
            end else begin
                work = large_value - small_value;
                for (i = 0; i < 11; i = i + 1) begin
                    if ((work != 0) && !work[10] && (exponent > 1)) begin
                        work = work << 1;
                        exponent = exponent - 1;
                    end
                end
            end

            if (work == 0) begin
                y = 16'h0000;
            end else begin
                round_up = work[2] & (work[1] | work[0] | work[3]);
                rounded = {1'b0, work[10:3]} + round_up;
                if (rounded[8]) begin
                    rounded = rounded >> 1;
                    exponent = exponent + 1;
                end
                if (exponent >= 255) begin
                    y = {result_sign, 8'hff, 7'b0};
                end else if (rounded[7]) begin
                    y = {result_sign, exponent[7:0], rounded[6:0]};
                end else begin
                    y = {result_sign, 8'h00, rounded[6:0]};
                end
            end
        end
    end
endmodule
