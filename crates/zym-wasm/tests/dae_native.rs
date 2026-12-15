#![cfg(feature = "dae")]

use zym_dae::{AdjointStorage, InitialCondition, TimeStepper};
use zym_wasm::{ZymContext, ZymDaeBuilder};

#[test]
fn wasm_dae_baumgarte_pendulum_and_adjoint_native() {
    let ctx = ZymContext::new(None);
    let syms = ctx.symbols("x y vx vy lam g m L").unwrap();
    let (px, py, vx, vy, lam, pg, pm, pl) = (
        &syms[0], &syms[1], &syms[2], &syms[3], &syms[4], &syms[5], &syms[6], &syms[7],
    );

    let mut b = ZymDaeBuilder::new(Some(ctx));
    let ix = b.add_state_expr(px, true).unwrap();
    let iy = b.add_state_expr(py, true).unwrap();
    let ivx = b.add_state_expr(vx, true).unwrap();
    let ivy = b.add_state_expr(vy, true).unwrap();
    let _il = b.add_state_expr(lam, false).unwrap();
    let _ig = b.add_param_expr(pg).unwrap();
    let _im = b.add_param_expr(pm).unwrap();
    let _i_l = b.add_param_expr(pl).unwrap();

    b.stamp_linear_m_const(0, ix, 1.0);
    b.stamp_f_nl_expr(0, &vx.neg().unwrap()).unwrap();
    b.stamp_linear_m_const(1, iy, 1.0);
    b.stamp_f_nl_expr(1, &vy.neg().unwrap()).unwrap();

    b.stamp_linear_m_const(2, ivx, 1.0);
    let two_lam_x = lam.mul(px).unwrap();
    b.stamp_f_nl_expr(2, &two_lam_x.add(&two_lam_x).unwrap())
        .unwrap();

    b.stamp_linear_m_const(3, ivy, 1.0);
    let two_lam_y = lam.mul(py).unwrap();
    let f3 = pg.add(&two_lam_y.add(&two_lam_y).unwrap()).unwrap();
    b.stamp_f_nl_expr(3, &f3).unwrap();

    let h = px
        .mul(px)
        .unwrap()
        .add(&py.mul(py).unwrap())
        .unwrap()
        .sub(&pl.mul(pl).unwrap())
        .unwrap();
    let row_c = b
        .add_baumgarte_native(&h, &[ix, iy], &[ivx, ivy], 500.0, 500.0)
        .unwrap();
    assert_eq!(row_c, 4);

    let model = b.compile().unwrap();
    assert_eq!(model.n_states(), 5);

    let length = 1.0_f64;
    let theta0 = 0.4_f64;
    let x0 = [
        length * theta0.sin(),
        -length * theta0.cos(),
        0.0,
        0.0,
        0.5 * 9.81 * theta0.cos() / length,
    ];
    let params = [9.81, 1.0, length];
    let n_steps = 100usize;
    let dt = 0.0005;
    let mut traj = vec![0.0; (n_steps + 1) * 5];
    assert!(model
        .transient_solve_slice(
            &params,
            &x0,
            dt,
            n_steps,
            &mut traj,
            &[],
            TimeStepper::Bdf2,
            2,
            InitialCondition::Fixed,
        )
        .unwrap());

    let mut max_drift = 0.0_f64;
    for k in 0..=n_steps {
        let xk = traj[k * 5];
        let yk = traj[k * 5 + 1];
        max_drift = max_drift.max((xk * xk + yk * yk - length * length).abs());
    }
    assert!(max_drift < 1e-8, "drift={max_drift}");

    let mut dl = vec![0.0; (n_steps + 1) * 5];
    dl[n_steps * 5] = traj[n_steps * 5];
    dl[n_steps * 5 + 2] = traj[n_steps * 5 + 2];
    let mut gx0 = [0.0; 5];
    let mut gp = [0.0; 3];
    model
        .discrete_adjoint_slice(
            &params,
            &x0,
            dt,
            n_steps,
            &dl,
            &mut gx0,
            &mut gp,
            &mut [],
            &[],
            TimeStepper::Bdf2,
            2,
            InitialCondition::Fixed,
            AdjointStorage::Auto,
        )
        .unwrap();

    // 5-point central FD on g = 9.81
    let eval_loss = |g_val: f64| -> f64 {
        let mut t = vec![0.0; (n_steps + 1) * 5];
        assert!(model
            .transient_solve_slice(
                &[g_val, 1.0, length],
                &x0,
                dt,
                n_steps,
                &mut t,
                &[],
                TimeStepper::Bdf2,
                2,
                InitialCondition::Fixed,
            )
            .unwrap());
        let xn = t[n_steps * 5];
        let vxn = t[n_steps * 5 + 2];
        0.5 * (xn * xn + vxn * vxn)
    };
    let h_fd = 1e-4 * params[0];
    let fd_g = (-eval_loss(params[0] + 2.0 * h_fd) + 8.0 * eval_loss(params[0] + h_fd)
        - 8.0 * eval_loss(params[0] - h_fd)
        + eval_loss(params[0] - 2.0 * h_fd))
        / (12.0 * h_fd);
    let abs_diff = (gp[0] - fd_g).abs();
    let rel_diff = abs_diff / fd_g.abs().max(1e-12);
    assert!(
        abs_diff < 1e-11 || rel_diff < 1e-8,
        "gp[0]={} fd_g={} abs={} rel={}",
        gp[0],
        fd_g,
        abs_diff,
        rel_diff
    );
}
