/*
 * machllm -- an 18 x 18 signed multiply, p = a * b two cycles later
 * (operands and product registered in the fabric; Yosys puts the
 * multiply in a DSP block).
 */
`default_nettype none
module mlm_mul18s #(
	// PI 0, PO 2: the operands straight from the caller's registers, two
	// product registers (the same two cycles; the first product register
	// can sit beside the DSP block, which is far from the rest)
	parameter PI = 1,               // operand registers
	parameter PO = 1                // product registers
) (
	input wire clk,
	input wire signed [17:0] a,
	input wire signed [17:0] b,
	output wire signed [35:0] p
);
	// Plain Verilog on purpose: Yosys maps the multiply to a DSP block
	// with the registers in the fabric. Instantiating MULT18X18D with
	// the block's own registers gave all-zero products on the board
	// (output register: not routed; input registers: did not load).
	reg signed [17:0] ar_r, br_r;
	wire signed [17:0] ar = PI ? ar_r : a, br = PI ? br_r : b;
	reg signed [35:0] pr, pr2;
	always @(posedge clk) begin
		ar_r <= a;
		br_r <= b;
		pr <= ar * br;
		pr2 <= pr;
	end
	assign p = (PO == 2) ? pr2 : pr;
endmodule
`default_nettype wire
