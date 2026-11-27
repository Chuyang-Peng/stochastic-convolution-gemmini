// ECE 6380 Group 8 -- testbench for sc_conv.
//
// For every (stream length, seed) config in data/sc_vectors/cfg.hex, runs all M
// patches through sc_conv and checks every output against the bit-exact
// Python model (data/sc_vectors/exp.hex). Also reports kernel cycles per config.
//
// Generate the vectors first:  python src/model/sc_model.py [--synthetic]
//
// Compile with -DTERN to test tern_conv (fixed-point ternary add/subtract)
// instead: it is checked against the exact integer reference (ref.hex) and
// runs one pass, since stream length and seed do not apply.
`timescale 1ns/1ps
`include "params.vh"

module tb_sc_conv;
    localparam M = `TB_M, K = `TB_K, NF = `TB_N, NCFG = `TB_NCFG;
    localparam WMAG = 5, LFSR_N = `TB_LFSR_N, OUT_W = 32;
`ifdef TERN
    localparam NRUN = 1;
`else
    localparam NRUN = NCFG;
`endif

    reg clk = 0, rst = 1, start = 0;
    reg  [2:0]              l_log;
    reg  [LFSR_N-1:0]       seed;
    reg  [2*K-1:0]          x_flat;
    reg  [(WMAG+1)*K*NF-1:0] w_flat;
    wire busy, done;
    wire [OUT_W*NF-1:0]     out_flat;

`ifdef TERN
    tern_conv
`else
    sc_conv
`endif
        #(.K(K), .NF(NF), .WMAG(WMAG), .LFSR_N(LFSR_N), .OUT_W(OUT_W)) dut (
        .clk(clk), .rst(rst), .start(start), .l_log(l_log), .seed(seed),
        .x_flat(x_flat), .w_flat(w_flat),
        .busy(busy), .done(done), .out_flat(out_flat));

    always #5 clk = ~clk;

    reg [1:0]          x_mem   [0:M*K-1];
    reg [WMAG:0]       w_mem   [0:NF*K-1];
    reg [11:0]         cfg_mem [0:NCFG-1];
    reg [31:0]         exp_mem [0:NCFG*M*NF-1];
    reg [31:0]         ref_mem [0:M*NF-1];

    integer c, m, k, f, errors, cfg_errors, t0, cycles;
    reg signed [31:0] got, want;

    initial begin
        $readmemh("x.hex",   x_mem);
        $readmemh("w.hex",   w_mem);
        $readmemh("cfg.hex", cfg_mem);
        $readmemh("exp.hex", exp_mem);
        $readmemh("ref.hex", ref_mem);

        for (f = 0; f < NF; f = f + 1)
            for (k = 0; k < K; k = k + 1)
                w_flat[(WMAG+1)*(K*f + k) +: WMAG+1] = w_mem[f*K + k];

        errors = 0;
        repeat (3) @(posedge clk);
        rst <= 0;

        for (c = 0; c < NRUN; c = c + 1) begin
            l_log      = cfg_mem[c][11:8];
            seed       = cfg_mem[c][LFSR_N-1:0];
            cfg_errors = 0;
            t0         = $time;
            for (m = 0; m < M; m = m + 1) begin
                for (k = 0; k < K; k = k + 1)
                    x_flat[2*k +: 2] = x_mem[m*K + k];
                @(posedge clk) start <= 1;
                @(posedge clk) start <= 0;
                @(posedge done);
                #1;
                for (f = 0; f < NF; f = f + 1) begin
                    got  = out_flat[OUT_W*f +: OUT_W];
`ifdef TERN
                    want = ref_mem[m*NF + f];
`else
                    want = exp_mem[(c*M + m)*NF + f];
`endif
                    if (got !== want) begin
                        if (cfg_errors < 5)
                            $display("  MISMATCH L=%0d seed=%0d patch %0d filter %0d: got %0d want %0d",
                                     1 << l_log, seed, m, f, got, want);
                        cfg_errors = cfg_errors + 1;
                    end
                end
            end
            cycles = ($time - t0) / 10;
`ifdef TERN
            $display("tern_conv : %0d/%0d match integer reference, %0d cycles for %0d patches",
                     M*NF - cfg_errors, M*NF, cycles, M);
`else
            $display("L=%3d seed=%2d : %0d/%0d match model, %0d cycles for %0d patches",
                     1 << l_log, seed, M*NF - cfg_errors, M*NF, cycles, M);
`endif
            errors = errors + cfg_errors;
        end

        if (errors == 0) $display("PASS");
        else             $display("FAIL: %0d mismatches", errors);
        $finish;
    end
endmodule
