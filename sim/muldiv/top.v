// machllm: the forked and the original multiply/divide unit side by side (sim/muldiv)
module top(input clk, input rst, input start, input [2:0] op, input [31:0] a, input [31:0] b,
           output r0, output r1, output [31:0] q0, output [31:0] q1);
	md_orig #(.FAST_MUL(1)) o (.clk(clk), .rst(rst), .start(start), .op(op), .a(a), .b(b), .ready(r0), .result(q0));
	md_new  #(.FAST_MUL(1)) n (.clk(clk), .rst(rst), .start(start), .op(op), .a(a), .b(b), .ready(r1), .result(q1));
endmodule
