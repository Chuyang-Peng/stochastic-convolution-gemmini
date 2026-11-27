// ECE 6380 Group 8 -- SC Gabor-convolution kernel (top level).
//
// Computes one patch against NF filters in parallel:
//   out[f] ~= sum_k x_k * w_kf      (x ternary, w in [-(2^WMAG-1), 2^WMAG-1])
// using one shared LFSR, K*NF SNG comparators, and NF up/down accumulators.
//
// Protocol:
//   1. hold x_flat (patch) and w_flat (weights) stable
//   2. pulse start for one cycle with l_log (stream length L = 2**l_log)
//      and seed (LFSR start state)
//   3. busy is high for L cycles; then done pulses for one cycle and
//      out_flat holds the NF results until the next start
// Latency per patch = L + 1 cycles; all NF filters finish together.
//
// Output scaling: est = (acc << WMAG) >>> l_log   (floor, matches the model)
// est is exact when L is a multiple of 2**LFSR_N.
module sc_conv #(
    parameter K      = 243,
    parameter NF     = 8,
    parameter WMAG   = 5,
    parameter LFSR_N = 5,
    parameter LLOG_W = 3,          // l_log width: L up to 2**(2**LLOG_W - 1)
    parameter LMAX_LOG = 7,        // largest supported l_log (L = 128)
    parameter OUT_W  = 32
) (
    input  wire                    clk,
    input  wire                    rst,
    input  wire                    start,
    input  wire [LLOG_W-1:0]       l_log,
    input  wire [LFSR_N-1:0]       seed,
    input  wire [2*K-1:0]          x_flat,
    input  wire [(WMAG+1)*K*NF-1:0] w_flat,   // filter f at [(WMAG+1)*K*f +: (WMAG+1)*K]
    output reg                     busy,
    output reg                     done,
    output wire [OUT_W*NF-1:0]     out_flat   // filter f at [OUT_W*f +: OUT_W]
);
    // -K <= per-cycle sum <= K ;  |acc| <= K * 2**LMAX_LOG
    localparam SUM_W = $clog2(K + 1) + 1;
    localparam ACC_W = $clog2(K + 1) + LMAX_LOG + 1;

    wire [LFSR_N-1:0] r;
    reg  [LMAX_LOG:0] cnt;
    reg  [LLOG_W-1:0] l_reg;

    sc_lfsr #(.N(LFSR_N)) u_lfsr (
        .clk(clk), .load(start), .seed(seed), .en(busy), .r(r));

    always @(posedge clk) begin
        if (rst) begin
            busy <= 1'b0;
            done <= 1'b0;
            cnt  <= 0;
        end else begin
            done <= 1'b0;
            if (start) begin
                busy  <= 1'b1;
                l_reg <= l_log;
                cnt   <= (1 << l_log) - 1;
            end else if (busy) begin
                if (cnt == 0) begin
                    busy <= 1'b0;
                    done <= 1'b1;
                end
                cnt <= cnt - 1;
            end
        end
    end

    genvar f;
    generate
        for (f = 0; f < NF; f = f + 1) begin : filt
            wire signed [SUM_W-1:0] sum;
            reg  signed [ACC_W-1:0] acc;

            sc_dot #(.K(K), .WMAG(WMAG), .LFSR_N(LFSR_N), .SUM_W(SUM_W)) u_dot (
                .x_flat(x_flat),
                .w_flat(w_flat[(WMAG+1)*K*f +: (WMAG+1)*K]),
                .r(r),
                .sum(sum));

            always @(posedge clk) begin
                if (start)     acc <= 0;
                else if (busy) acc <= acc + sum;
            end

            // rescale count back to the integer dot-product range
            wire signed [OUT_W-1:0] acc_ext = acc;
            assign out_flat[OUT_W*f +: OUT_W] = (acc_ext <<< WMAG) >>> l_reg;
        end
    endgenerate
endmodule
