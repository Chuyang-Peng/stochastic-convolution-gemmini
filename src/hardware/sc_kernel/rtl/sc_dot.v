// ECE 6380 Group 8 -- one SC dot-product lane array (one filter).
//
// Purely combinational, evaluated once per stream cycle. For each of the K
// lanes:
//   bit_k  = (x_k != 0) && (r < |w_k| << (LFSR_N - WMAG))   // SNG + ternary gate
//   sign_k = sign(x_k) XOR sign(w_k)
// and the output is  sum_k (sign_k ? -bit_k : +bit_k), i.e. popcount of the
// positive lanes minus popcount of the negative lanes. The caller accumulates
// this over L cycles (counter-based addition, exact -- no OR gates).
//
// Input encoding:
//   x_flat[2k+1:2k]                   ternary x_k, 2-bit two's complement
//                                     (01 = +1, 11 = -1, 00 = 0; 10 is unused)
//   w_flat[(WMAG+1)(k+1)-1 : (WMAG+1)k] {sign, |w|} sign-magnitude weight
module sc_dot #(
    parameter K      = 243,
    parameter WMAG   = 5,
    parameter LFSR_N = 5,
    parameter SUM_W  = 10          // must hold -K .. +K
) (
    input  wire [2*K-1:0]        x_flat,
    input  wire [(WMAG+1)*K-1:0] w_flat,
    input  wire [LFSR_N-1:0]     r,
    output wire signed [SUM_W-1:0] sum
);
    wire [K-1:0] pos, neg;

    genvar k;
    generate
        for (k = 0; k < K; k = k + 1) begin : lane
            wire [1:0]      x   = x_flat[2*k +: 2];
            wire            ws  = w_flat[(WMAG+1)*k + WMAG];
            wire [WMAG-1:0] wm  = w_flat[(WMAG+1)*k +: WMAG];
            wire [LFSR_N-1:0] thr = {wm, {(LFSR_N-WMAG){1'b0}}};
            wire            b   = (x[0]) && (r < thr);   // x != 0  <=>  x[0]
            wire            s   = x[1] ^ ws;
            assign pos[k] = b & ~s;
            assign neg[k] = b &  s;
        end
    endgenerate

    // popcounts -- written as loops; synthesis builds the adder trees
    function [SUM_W-1:0] popcount(input [K-1:0] v);
        integer i;
        begin
            popcount = 0;
            for (i = 0; i < K; i = i + 1)
                popcount = popcount + v[i];
        end
    endfunction

    assign sum = $signed(popcount(pos)) - $signed(popcount(neg));
endmodule
