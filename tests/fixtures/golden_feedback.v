// Register feedback loop: ff_a -> buf chain -> ff_b -> nand -> ff_a.
// Cells are listed sink-first so netlist order is NOT a valid timing order.
module golden_feedback (
    input  clk,
    input  en,
    output q
);
    wire qa, qb, n1, n2, n3, da;

    sky130_fd_sc_hd__nand2_1 u_nand (.A(qb), .B(en), .Y(da));
    sky130_fd_sc_hd__dfxtp_1 u_ffb (.CLK(clk), .D(n3), .Q(qb));
    sky130_fd_sc_hd__buf_1   u_b3  (.A(n2), .X(n3));
    sky130_fd_sc_hd__buf_1   u_b2  (.A(n1), .X(n2));
    sky130_fd_sc_hd__buf_1   u_b1  (.A(qa), .X(n1));
    sky130_fd_sc_hd__dfxtp_1 u_ffa (.CLK(clk), .D(da), .Q(qa));
    assign q = qb;
endmodule
