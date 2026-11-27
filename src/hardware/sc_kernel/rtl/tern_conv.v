// ECE 6380 Group 8 -- fixed-point ternary add/subtract kernel (comparison baseline).
//
// Same job, same interface and same weight storage as sc_conv, but exact
// fixed-point arithmetic. Because every input is -1, 0 or +1, no multiplier
// is needed: lane k contributes +|w|, -|w| or 0, chosen by sign(x) XOR sign(w),
// and an adder tree sums the K lanes. This is the "fair" fixed-point design
// the proposal asks for: SC has to beat this, not a general int8 MAC.
//
// Protocol (matches sc_conv so the two can share testbench and vectors):
//   1. hold x_flat (patch) and w_flat (weights) stable
//   2. pulse start for one cycle
//   3. busy is high for one cycle, then done pulses and out_flat holds the
//      NF exact results until the next start
// l_log and seed are accepted for interface compatibility and ignored.
//
// The K-input adder tree is purely combinational between two registers; for
// synthesis at a target clock, add pipeline registers or relax the clock and
// report the achieved frequency next to sc_conv's.
module tern_conv #(
    parameter K      = 243,
    parameter NF     = 8,
    parameter WMAG   = 5,
    parameter LFSR_N = 5,          // unused, kept for a drop-in interface
    parameter LLOG_W = 3,          // unused
    parameter OUT_W  = 32
) (
    input  wire                    clk,
    input  wire                    rst,
    input  wire                    start,
    input  wire [LLOG_W-1:0]       l_log,      // ignored
    input  wire [LFSR_N-1:0]       seed,       // ignored
    input  wire [2*K-1:0]          x_flat,
    input  wire [(WMAG+1)*K*NF-1:0] w_flat,    // filter f at [(WMAG+1)*K*f +: (WMAG+1)*K]
    output reg                     busy,
    output reg                     done,
    output wire [OUT_W*NF-1:0]     out_flat
);
    // |sum| <= K * (2**WMAG - 1)
    localparam SUM_W = $clog2(K * ((1 << WMAG) - 1) + 1) + 1;
    localparam TERM_W = WMAG + 1;

    always @(posedge clk) begin
        if (rst) begin
            busy <= 1'b0;
            done <= 1'b0;
        end else begin
            busy <= start;
            done <= busy;
        end
    end

    genvar f, k;
    generate
        for (f = 0; f < NF; f = f + 1) begin : filt
            wire signed [TERM_W-1:0] term [0:K-1];

            for (k = 0; k < K; k = k + 1) begin : lane
                wire [1:0]      x  = x_flat[2*k +: 2];
                wire            ws = w_flat[(WMAG+1)*(K*f + k) + WMAG];
                wire [WMAG-1:0] wm = w_flat[(WMAG+1)*(K*f + k) +: WMAG];
                wire signed [TERM_W-1:0] pos = {1'b0, wm};
                // x != 0 <=> x[0];  negative term when sign(x) != sign(w)
                assign term[k] = !x[0]       ? {TERM_W{1'b0}} :
                                 (x[1] ^ ws) ? -pos : pos;
            end

            // adder tree -- written as a loop; synthesis builds the tree
            reg signed [SUM_W-1:0] sum;
            integer i;
            always @(*) begin
                sum = 0;
                for (i = 0; i < K; i = i + 1)
                    sum = sum + term[i];
            end

            reg signed [SUM_W-1:0] res;
            always @(posedge clk)
                if (busy) res <= sum;   // inputs are stable while busy

            wire signed [OUT_W-1:0] res_ext = res;
            assign out_flat[OUT_W*f +: OUT_W] = res_ext;
        end
    endgenerate
endmodule
