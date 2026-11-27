// ECE 6380 Group 8 -- LFSR for the stochastic number generator.
//
// N-bit Fibonacci LFSR, shifts left, new bit enters at bit 0. The all-zero
// state is inserted (de Bruijn trick: flip the feedback when the low N-1 bits
// are zero), so the period is exactly 2**N and every value 0 .. 2**N-1 appears
// once per period. Any state, including 0, is a legal seed.
//
// Must match lfsr_sequence() in model/sc_model.py.
module sc_lfsr #(
    parameter N = 5
) (
    input  wire         clk,
    input  wire         load,      // load seed (takes priority over en)
    input  wire [N-1:0] seed,
    input  wire         en,        // advance one step
    output reg  [N-1:0] r
);
    // Maximal-length tap masks, same as TAPS in sc_model.py
    localparam [7:0] MASK = (N == 4) ? 8'b0000_1100 :
                            (N == 5) ? 8'b0001_0100 :
                            (N == 6) ? 8'b0011_0000 :
                            (N == 7) ? 8'b0110_0000 :
                                       8'b1011_1000;   // N == 8

    wire fb = (^(r & MASK[N-1:0])) ^ (r[N-2:0] == {(N-1){1'b0}});

    always @(posedge clk) begin
        if (load)    r <= seed;
        else if (en) r <= {r[N-2:0], fb};
    end

    initial begin
        if (N < 4 || N > 8) begin
            $display("sc_lfsr: N=%0d not supported (4..8)", N);
            $finish;
        end
    end
endmodule
