// Two launch flops reach one capture flop: ff_slow through a buffer chain,
// ff_fast directly. A false path on ff_slow -> ff_cap must not hide ff_fast.
module golden_two_launch (
    input  clk,
    input  a,
    input  b,
    output q
);
    wire qs, qf, n1, n2, n3, n4, d;
    sky130_fd_sc_hd__dfxtp_1 ff_slow (.CLK(clk), .D(a), .Q(qs));
    sky130_fd_sc_hd__dfxtp_1 ff_fast (.CLK(clk), .D(b), .Q(qf));
    sky130_fd_sc_hd__buf_1 u1 (.A(qs), .X(n1));
    sky130_fd_sc_hd__buf_1 u2 (.A(n1), .X(n2));
    sky130_fd_sc_hd__buf_1 u3 (.A(n2), .X(n3));
    sky130_fd_sc_hd__buf_1 u4 (.A(n3), .X(n4));
    sky130_fd_sc_hd__and2_1 u_and (.A(n4), .B(qf), .X(d));
    sky130_fd_sc_hd__dfxtp_1 ff_cap (.CLK(clk), .D(d), .Q(q));
endmodule
