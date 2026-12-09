#/////////////////////////////////////////////////
__author__      = "Chengshun Shang (Utrecht University)"
__copyright__   = "Copyright (C) 2026-present by Chengshun Shang"
__version__     = "0.0.1"
__maintainer__  = "Chengshun Shang"
__email__       = "c.shang@uu.nl"
__status__      = "development"
__date__        = "May 5, 2026"
__license__     = "MIT License"
#/////////////////////////////////////////////////

import numpy as np
from scipy import sparse

from fastslippy.pre_processing.grid import Grid
from fastslippy.pre_processing.model_parameters import (
    BCType,
    FaultMode,
    ModelParameters,
)
from fastslippy.utilities.grid_operators import (
    build_recovery_operators,
    finite_difference_weights,
)


class MatrixBuilder:
    """
    Assembles the sparse stiffness matrix LH and right-hand-side vector RH
    for the quasi-static elastic equilibrium problem on the staggered grid.

    The stencil follows the original MATLAB build_LH / build_RH logic exactly.
    """

    def __init__(self, p: ModelParameters, grid: Grid):
        self.p    = p
        self.grid = grid
        if grid.is_nonuniform:
            if not p.allow_nonuniform_solver:
                raise ValueError(
                    "Nonuniform (stretched) mesh is enabled, "
                    "please set allow_nonuniform_solver=True to run it explicitly."
                )
        self._is_uniform = not (grid.is_nonuniform_x or grid.is_nonuniform_y)
        self._precompute_local_steps()
        self._precompute_rhs_layout()

    # Helper: global DOF indices
    @staticmethod
    def _dofs(ix: int, iy: int, Ny: int):
        """Return (kux, kuy) 0-based DOF indices for node (ix, iy)."""
        kux = ((ix) * (Ny + 1) + iy) * 2        # ux DOF (0-based)
        kuy = kux + 1                            # uy DOF (0-based)
        return kux, kuy

    @staticmethod
    def _local_step(coords: np.ndarray, idx: int) -> float:
        if idx <= 0:
            return float(coords[1] - coords[0])
        if idx >= coords.size - 1:
            return float(coords[-1] - coords[-2])
        return float(0.5 * (coords[idx + 1] - coords[idx - 1]))

    @staticmethod
    def _second_derivative_weights(coords: np.ndarray, idx: int):
        """
        Return (left, center, right, scale) for d2/dx2 on a nonuniform 1D grid.
        The `scale` is the squared local mean spacing and is used to keep the row
        scaling consistent with the legacy uniform formulation.
        """
        h_l = float(coords[idx] - coords[idx - 1])
        h_r = float(coords[idx + 1] - coords[idx])
        coeff_l = 2.0 / (h_l * (h_l + h_r))
        coeff_c = -2.0 / (h_l * h_r)
        coeff_r = 2.0 / (h_r * (h_l + h_r))
        h_m = 0.5 * (h_l + h_r)
        return coeff_l, coeff_c, coeff_r, h_m * h_m

    @staticmethod
    def _spacing_metrics(coords: np.ndarray):
        """Return MATLAB grid_metrics-style backward/forward/centred spacing."""

        coords = np.asarray(coords, dtype=float)
        differences = np.diff(coords)
        backward = np.concatenate(([differences[0]], differences))
        forward = np.concatenate((backward[1:], [backward[-1]]))
        centred = 0.5 * (backward + forward)
        return backward, forward, centred

    def _precompute_local_steps(self):
        p, g = self.p, self.grid
        Nx, Ny = p.Nx, p.Ny

        self._hxm_uy, self._hxp_uy, self._dx_xuy = self._spacing_metrics(g.xp)
        self._hym_uy, self._hyp_uy, self._dy_yuy = self._spacing_metrics(g.y)
        self._hxm_ux, self._hxp_ux, self._dx_xux = self._spacing_metrics(g.x)
        self._hym_ux, self._hyp_ux, self._dy_yux = self._spacing_metrics(g.yp)

    def _precompute_rhs_layout(self):
        p = self.p
        Nx, Ny = p.Nx, p.Ny

        self._mid = Nx // 2
        self._iy_int = np.arange(1, Ny - 1)  # interior iy for uy rows and ux interior rows

        self._ix_uy_y_boundaries = np.arange(1, Nx)  # exclude left/right boundaries by precedence
        self._ix_uy_left = np.arange(1, self._mid)  # effective else branch ix <= mid with ix==mid excluded
        self._ix_uy_right = np.arange(self._mid + 2, Nx)  # effective else branch ix >= mid+2

        self._ix_ux_all = np.arange(Nx)
        self._ix_ux_left = np.arange(1, self._mid)  # effective else branch ix < mid+1 with ix==mid excluded
        self._ix_ux_right = np.arange(self._mid + 2, Nx - 1)  # effective else branch ix > mid+1

        self._kuy = np.empty((Ny, Nx + 1), dtype=int)
        self._kux = np.empty((Ny + 1, Nx), dtype=int)
        for ix in range(Nx + 1):
            for iy in range(Ny + 1):
                kux, kuy = self._dofs(ix, iy, Ny)
                if iy < Ny:
                    self._kuy[iy, ix] = kux + 1
                if ix < Nx:
                    self._kux[iy, ix] = kux

        case_type = p.case_type.value if hasattr(p.case_type, "value") else str(p.case_type)
        self._case_type = case_type.lower()
        self._rh = np.zeros(self.grid.N, dtype=float)

    def _has_horizontal_override(self, face_name: str, component: str) -> bool:
        """Return whether either fault-separated section overrides a face BC."""
        face = getattr(self.p.bc, face_name)
        return (
            getattr(face.left, component).is_set
            or getattr(face.right, component).is_set
        )

    def _horizontal_bc(self, face_name: str, component: str, ix: int):
        """Resolve a top/bottom BC at one staggered-grid x index.

        The fault duplicates the tangential ``uy`` trace at ``mid`` and
        ``mid + 1``; the former belongs to the left section and the latter to
        the right.  The single normal ``ux`` value at ``mid`` belongs to the
        left section whenever it is owned by the outer boundary.

        Unset section values inherit the effective legacy condition.  This
        includes the historical Lab right-half loading and California deep
        boundary sign convention.
        """
        face = getattr(self.p.bc, face_name)
        side_name = "left" if ix <= self._mid else "right"
        override = getattr(getattr(face, side_name), component)
        if override.is_set:
            return override.type, override.value

        base = getattr(face, component)
        value = base.value
        has_fault = self.p.fault_mode is not FaultMode.NONE

        if (
            self._case_type == "lab"
            and has_fault
            and component == "uy"
            and base.type == BCType.VELOCITY
            and side_name == "left"
        ):
            value = 0.0
        elif (
            self._case_type == "california"
            and has_fault
            and face_name == "bottom"
            and component == "uy"
            and base.type == BCType.VELOCITY
        ):
            value = -base.value if side_name == "left" else base.value
        elif (
            self._case_type == "california"
            and face_name == "bottom"
            and component == "ux"
            and base.type == BCType.VELOCITY
        ):
            # The legacy California ux layout leaves the fault-line index at
            # zero and applies opposite values strictly to either side.
            if ix == self._mid:
                value = 0.0
            else:
                value = -base.value if side_name == "left" else base.value

        return base.type, value

    def build_LH(self) -> sparse.csr_matrix:
        p, g = self.p, self.grid
        Nx, Ny, N = p.Nx, p.Ny, g.N
        lam, G   = p.lam, p.G
        sina, cosa = g.sina, g.cosa
        dx_xuy = self._dx_xuy
        dy_yuy = self._dy_yuy
        dx_xux = self._dx_xux
        dy_yux = self._dy_yux
        use_coordinate_nonuniform_operator = not self._is_uniform
        is_california = self._case_type == "california"
        has_fault = p.fault_mode is not FaultMode.NONE
        is_vertical_fault = np.isclose(cosa, 0.0, rtol=0.0, atol=1.0e-14)
        fault_reaches_surface = has_fault and p.fault_reaches_surface
        fault_reaches_bottom = has_fault and p.fault_reaches_bottom
        recovery = build_recovery_operators(g.x, g.y, g.xp, g.yp)

        rows, cols, vals = [], [], []
        _point_weight_cache = {}

        def add(r, c, v):
            rows.append(r); cols.append(c); vals.append(v)

        def add_ux(ix, iy, value):
            """Add a coefficient for ux(ix, iy) to a fault-interface row."""
            kux_local, _ = self._dofs(ix, iy, Ny)
            add(fault_row, kux_local, fault_scale * value)

        def add_uy(ix, iy, value):
            """Add a coefficient for uy(ix, iy) to a fault-interface row."""
            _, kuy_local = self._dofs(ix, iy, Ny)
            add(fault_row, kuy_local, fault_scale * value)

        def sparse_row_entries(matrix: sparse.csr_matrix, row: int):
            """Return non-zero column/value pairs from one recovery row."""
            start, stop = matrix.indptr[row : row + 2]
            return zip(matrix.indices[start:stop], matrix.data[start:stop])

        def point_weights(coords: np.ndarray, target: float, indices, derivative: int):
            """Polynomial-exact weights for a derivative at an off-grid point.

            The velocity components live on staggered grids.  On a stretched
            mesh a mixed derivative therefore cannot be obtained by applying
            a uniform-grid ``dx/dy`` correction to the old four-point stencil:
            the derivative has to be evaluated at the actual target point.
            Three neighbouring points give a second-order, quadratic-exact
            approximation for derivative orders zero, one, and two.
            """
            key = (id(coords), float(target), tuple(indices), derivative)
            cached = _point_weight_cache.get(key)
            if cached is not None:
                return cached
            pts = np.asarray(coords)[list(indices)]
            weights = finite_difference_weights(target, pts, derivative)
            _point_weight_cache[key] = weights
            return weights

        def add_tensor_derivative(row, component, x_coords, x_indices, x_target,
                                  x_order, y_coords, y_indices, y_target,
                                  y_order, coefficient):
            """Add a staggered-grid tensor-product derivative to ``row``."""
            wx = point_weights(x_coords, x_target, x_indices, x_order)
            wy = point_weights(y_coords, y_target, y_indices, y_order)
            for j, wxj in zip(x_indices, wx):
                for i, wyi in zip(y_indices, wy):
                    kux_local, kuy_local = self._dofs(j, i, Ny)
                    add(row, kux_local if component == "ux" else kuy_local,
                        coefficient * wxj * wyi)

        def three_point_stencil(size: int, centre: int):
            """Return a valid three-point stencil, one-sided near an edge."""
            start = min(max(centre - 1, 0), size - 3)
            return (start, start + 1, start + 2)

        def nearest_three_point_stencil(coords: np.ndarray, target: float):
            """Return the three coordinate nodes nearest to an off-grid target."""
            nearest = np.argsort(np.abs(np.asarray(coords) - target))[:3]
            return tuple(sorted(int(index) for index in nearest))

        def add_horizontal_normal_traction(row, x_target, y_target, scale):
            """Add ``scale * sigma_zz`` using the actual staggered nodes."""
            x_ux = nearest_three_point_stencil(g.x, x_target)
            y_ux = nearest_three_point_stencil(g.yp, y_target)
            x_uy = nearest_three_point_stencil(g.xp, x_target)
            y_uy = nearest_three_point_stencil(g.y, y_target)
            add_tensor_derivative(
                row, "ux", g.x, x_ux, x_target, 1,
                g.yp, y_ux, y_target, 0, scale * lam,
            )
            add_tensor_derivative(
                row, "uy", g.xp, x_uy, x_target, 0,
                g.y, y_uy, y_target, 1, scale * (lam + 2.0 * G),
            )
            add_tensor_derivative(
                row, "uy", g.xp, x_uy, x_target, 1,
                g.y, y_uy, y_target, 0, -scale * 2.0 * G * cosa,
            )

        def add_horizontal_shear_traction(row, x_target, y_target, scale):
            """Add the scaled horizontal shear-traction bracket."""
            x_ux = nearest_three_point_stencil(g.x, x_target)
            y_ux = nearest_three_point_stencil(g.yp, y_target)
            x_uy = nearest_three_point_stencil(g.xp, x_target)
            y_uy = nearest_three_point_stencil(g.y, y_target)
            a2 = 1.0 - 2.0 * cosa * cosa
            add_tensor_derivative(
                row, "ux", g.x, x_ux, x_target, 0,
                g.yp, y_ux, y_target, 1, scale,
            )
            add_tensor_derivative(
                row, "uy", g.xp, x_uy, x_target, 1,
                g.y, y_uy, y_target, 0, scale * a2,
            )
            add_tensor_derivative(
                row, "ux", g.x, x_ux, x_target, 1,
                g.yp, y_ux, y_target, 0, -scale * cosa,
            )
            add_tensor_derivative(
                row, "uy", g.xp, x_uy, x_target, 0,
                g.y, y_uy, y_target, 1, scale * cosa,
            )

        def add_vertical_normal_traction(row, x_target, y_target, scale):
            """Add ``scale * sigma_xx`` at a vertical boundary."""
            x_ux = nearest_three_point_stencil(g.x, x_target)
            y_ux = nearest_three_point_stencil(g.yp, y_target)
            x_uy = nearest_three_point_stencil(g.xp, x_target)
            y_uy = nearest_three_point_stencil(g.y, y_target)
            add_tensor_derivative(
                row, "ux", g.x, x_ux, x_target, 1,
                g.yp, y_ux, y_target, 0, scale * (lam + 2.0 * G),
            )
            add_tensor_derivative(
                row, "uy", g.xp, x_uy, x_target, 0,
                g.y, y_uy, y_target, 1, scale * lam,
            )
            add_tensor_derivative(
                row, "ux", g.x, x_ux, x_target, 0,
                g.yp, y_ux, y_target, 1, -scale * 2.0 * G * cosa,
            )

        def add_vertical_shear_traction(row, x_target, y_target, scale):
            """Add the scaled vertical shear-traction bracket."""
            x_ux = nearest_three_point_stencil(g.x, x_target)
            y_ux = nearest_three_point_stencil(g.yp, y_target)
            x_uy = nearest_three_point_stencil(g.xp, x_target)
            y_uy = nearest_three_point_stencil(g.y, y_target)
            a2 = 1.0 - 2.0 * cosa * cosa
            add_tensor_derivative(
                row, "uy", g.xp, x_uy, x_target, 1,
                g.y, y_uy, y_target, 0, scale,
            )
            add_tensor_derivative(
                row, "ux", g.x, x_ux, x_target, 0,
                g.yp, y_ux, y_target, 1, scale * a2,
            )
            add_tensor_derivative(
                row, "ux", g.x, x_ux, x_target, 1,
                g.yp, y_ux, y_target, 0, scale * cosa,
            )
            add_tensor_derivative(
                row, "uy", g.xp, x_uy, x_target, 0,
                g.y, y_uy, y_target, 1, -scale * cosa,
            )

        for ix in range(Nx+1):           # 0 … Nx  (MATLAB 1 … Nx+1)
            for iy in range(Ny+1):       # 0 … Ny

                kux, kuy = self._dofs(ix, iy, Ny)
                fault_row = None
                fault_scale = None
                mid = (Nx) // 2            # fault column index (0-based)

                # ── uy equation (iy < Ny) ──────────────────────────────
                if iy < Ny:
                    dx_loc = dx_xuy[ix]
                    dy_loc = dy_yuy[iy]
                    top_uy_type, _ = self._horizontal_bc("top", "uy", ix)
                    bottom_uy_type, _ = self._horizontal_bc("bottom", "uy", ix)
                    if ix == 0: #left boundary
                        if p.bc.left.uy.type == BCType.FREE:
                            add(kuy, kuy, 1);  add(kuy, kuy + (Ny+1)*2, -1)
                        elif p.bc.left.uy.type == BCType.FIXED or p.bc.left.uy.type == BCType.VELOCITY:
                            add(kuy, kuy, 1)
                            if is_california:
                                add(kuy, kuy + (Ny+1)*2, 1)
                        elif p.bc.left.uy.type in (
                            BCType.TRACTION, BCType.TRACTION_FREE
                        ):
                            shear_scale = dx_loc / sina
                            add_vertical_shear_traction(
                                kuy, g.xp[0], g.y[iy], shear_scale
                            )
                        else:
                            raise ValueError(f"Unknown BC type: {p.bc.left.uy.type}")
                    elif ix == Nx: #right boundary
                        if p.bc.right.uy.type == BCType.FREE:
                            add(kuy, kuy, 1);  add(kuy, kuy - (Ny+1)*2, -1)
                        elif p.bc.right.uy.type == BCType.FIXED or p.bc.right.uy.type == BCType.VELOCITY:
                            add(kuy, kuy, 1)
                            if is_california:
                                add(kuy, kuy - (Ny+1)*2, 1)
                        elif p.bc.right.uy.type in (
                            BCType.TRACTION, BCType.TRACTION_FREE
                        ):
                            shear_scale = dx_loc / sina
                            add_vertical_shear_traction(
                                kuy, g.xp[-1], g.y[iy], shear_scale
                            )
                        else:
                            raise ValueError(f"Unknown BC type: {p.bc.right.uy.type}")
                    elif iy == 0 and not (
                        fault_reaches_surface and ix in (mid, mid + 1)
                    ): #top boundary (y=0 / free surface)
                        if top_uy_type == BCType.FREE:
                            #add(kuy, kuy, 1);  add(kuy, kuy + (Ny+1)*2, -1)
                            add(kuy, kuy, 1);  add(kuy, kuy + 2, -1)
                        elif top_uy_type in (BCType.FIXED, BCType.VELOCITY):
                            add(kuy, kuy, 1)
                        elif top_uy_type in (
                            BCType.TRACTION, BCType.TRACTION_FREE
                        ):
                            normal_scale = dx_loc / G
                            add_horizontal_normal_traction(
                                kuy, g.xp[ix], g.y[0], normal_scale
                            )
                        else:
                            raise ValueError(
                                f"BC type: {top_uy_type} is not supported "
                                "for top boundary yet."
                            )
                    elif iy == Ny - 1 and fault_reaches_bottom and ix == mid:
                        # Fault/bottom trace: retain the prescribed creeping
                        # jump.  The companion fault-face row (ix=mid+1) must
                        # remain the interface shear-traction-continuity row,
                        # just as it does at the free-surface trace.  Applying
                        # a bottom traction stencil there crosses the duplicated
                        # uy values and interprets rigid fault slip as strain.
                        add(kuy, kuy, -1)
                        add(kuy, kuy + (Ny+1)*2, 1)
                    # Ordinary deep-boundary row, excluding a fault trace row.
                    elif iy == Ny - 1 and not (
                        fault_reaches_bottom
                        and ix == mid + 1
                            and bottom_uy_type in (
                                BCType.TRACTION, BCType.TRACTION_FREE
                            )
                    ):
                        if bottom_uy_type in (BCType.FIXED, BCType.VELOCITY):
                            add(kuy, kuy, 1)
                        elif bottom_uy_type == BCType.FREE:
                            #add(kuy, kuy, 1);  add(kuy, kuy - (Ny+1)*2, -1)
                            add(kuy, kuy, 1);  add(kuy, kuy - 2, -1)
                        elif bottom_uy_type in (
                            BCType.TRACTION, BCType.TRACTION_FREE
                        ):
                            normal_scale = dx_loc / G
                            add_horizontal_normal_traction(
                                kuy, g.xp[ix], g.y[-1], normal_scale
                            )
                        else:
                            raise ValueError(
                                f"BC type: {bottom_uy_type} is not supported "
                                "for bottom boundary yet."
                            )
                    elif has_fault and ix == mid:
                        # Fault left side
                        add(kuy, kuy, -1); add(kuy, kuy + (Ny+1)*2, 1)
                    elif has_fault and is_vertical_fault and ix == mid + 1:
                        # Preserve the mirror-decoupled row for any vertical
                        # fault; this is a geometric property, not a BP3 one.
                        dx_fault = dx_xuy[ix]
                        dy_fault = dy_yuy[iy]
                        spacing_left = g.xp[ix - 1] - g.xp[ix - 2]
                        spacing_right = g.xp[ix + 1] - g.xp[ix]
                        scale_left = dx_fault / spacing_left
                        scale_right = dx_fault / spacing_right
                        add(kuy, kuy - 2*(Ny+1)*2, scale_left)
                        add(kuy, kuy - (Ny+1)*2, -scale_left)
                        add(kuy, kuy, -scale_right)
                        add(kuy, kuy + (Ny+1)*2, scale_right)

                        if iy == 0:
                            wy = finite_difference_weights(
                                g.y[0], g.y[:3], 1
                            )
                            for iy_d, weight in enumerate(wy):
                                add(
                                    kuy,
                                    kuy - (Ny+1)*2 + 2*iy_d,
                                    cosa * dx_fault * weight,
                                )
                                add(
                                    kuy,
                                    kuy + 2*iy_d,
                                    -cosa * dx_fault * weight,
                                )
                        else:
                            coefficient_left = cosa * dx_fault / (2 * dy_fault)
                            coefficient_right = -coefficient_left
                            add(kuy, kuy - (Ny+1)*2 - 2, -coefficient_left)
                            add(kuy, kuy - (Ny+1)*2 + 2, coefficient_left)
                            add(kuy, kuy - 2, -coefficient_right)
                            add(kuy, kuy + 2, coefficient_right)

                        add(kuy, kux, cosa / 2)
                        add(kuy, kux + 2, cosa / 2)
                        add(kuy, kux - (Ny+1)*2, -cosa)
                        add(kuy, kux - (Ny+1)*2 + 2, -cosa)
                        add(kuy, kux - 2*(Ny+1)*2, cosa / 2)
                        add(kuy, kux - 2*(Ny+1)*2 + 2, cosa / 2)
                    elif has_fault and ix == mid + 1:
                        # Enforce tau(left)-tau(right)=0 using precisely the
                        # same staggered, coordinate-aware operator as
                        # StressCalUtil.compute_stress_fields.
                        fault_row = kuy
                        jl, jr = mid - 1, mid + 1
                        dx_uy = np.diff(g.xp)
                        dy_ux = np.diff(g.yp)
                        # The recovered expression below is tau/G.  Scale the
                        # row by a local length, as the legacy dimensionless
                        # matrix did, so sparse factorization remains well
                        # conditioned without altering the constraint.
                        fault_scale = dx_uy[jr]
                        a2 = 1.0 - 2.0 * cosa * cosa

                        # uy_x
                        add_uy(jl + 1, iy,  1.0 / dx_uy[jl])
                        add_uy(jl,     iy, -1.0 / dx_uy[jl])
                        add_uy(jr + 1, iy, -1.0 / dx_uy[jr])
                        add_uy(jr,     iy,  1.0 / dx_uy[jr])

                        # (1-2*cos(a)^2) ux_y
                        cy = a2 / dy_ux[iy]
                        add_ux(jl, iy + 1,  cy); add_ux(jl, iy, -cy)
                        add_ux(jr, iy + 1, -cy); add_ux(jr, iy,  cy)

                        # Reuse the exact sparse derivative/interpolation rows
                        # used by StressCalUtil.  A hard-coded 1/2 average is
                        # inconsistent on a stretched mesh for every case.
                        for j, sign in ((jl, 1.0), (jr, -1.0)):
                            for iy_d, wy in sparse_row_entries(
                                recovery.midpoint_y_to_node, iy
                            ):
                                for ix_d, wx in sparse_row_entries(
                                    recovery.derivative_x, j
                                ):
                                    add_ux(ix_d, iy_d, cosa * sign * wy * wx)

                        for j, sign in ((jl, 1.0), (jr, -1.0)):
                            for ix_u, wx in sparse_row_entries(
                                recovery.midpoint_x_to_node, j
                            ):
                                for iy_d, wy in sparse_row_entries(
                                    recovery.derivative_y, iy
                                ):
                                    add_uy(ix_u, iy_d, -cosa * sign * wx * wy)
                    else:
                        # Interior bulk
                        if self._is_uniform:
                            r2 = dx_loc*dx_loc / dy_loc/dy_loc * (lam + 2*G) / G
                            add(kuy, kuy, -2 - 2*r2)
                            add(kuy, kuy - (Ny+1)*2, 1)
                            add(kuy, kuy + (Ny+1)*2, 1)
                            add(kuy, kuy - 2,  r2)
                            add(kuy, kuy + 2,  r2)
                        else:
                            cxl, cxc, cxr, sx = self._second_derivative_weights(g.xp, ix)
                            cyl, cyc, cyr, _ = self._second_derivative_weights(g.y, iy)
                            a2 = (lam + 2 * G) / G
                            add(kuy, kuy, sx * (cxc + a2 * cyc))
                            add(kuy, kuy - (Ny+1)*2, sx * cxl)
                            add(kuy, kuy + (Ny+1)*2, sx * cxr)
                            add(kuy, kuy - 2, sx * a2 * cyl)
                            add(kuy, kuy + 2, sx * a2 * cyr)
                            dx_loc = np.sqrt(sx)
                            # Coordinate-aware mixed derivatives.  The
                            # uniform-grid stencil below is not valid after
                            # stretching because ux and uy are staggered in
                            # both directions.
                            scale = sx
                            coordinate_scale = scale if use_coordinate_nonuniform_operator else 0.0
                            x_uy = three_point_stencil(Nx + 1, ix)
                            y_uy = three_point_stencil(Ny, iy)
                            b2 = (lam + G) / G
                            c3 = cosa * (lam + 3 * G) / G
                            # -c*(lambda+3G)/G uy_xy
                            add_tensor_derivative(kuy, "uy", g.xp, x_uy, g.xp[ix],
                                                  1, g.y, y_uy, g.y[iy], 1,
                                                  -coordinate_scale * c3)
                        fac = 1/dy_loc*dx_loc*(lam + G)/G
                        if self._is_uniform:
                            c_val = cosa/dy_loc*dx_loc*(lam + 3*G)/G/4
                            add(kuy, kuy + (Ny+1)*2 - 2,   c_val)
                            add(kuy, kuy + (Ny+1)*2 + 2,  -c_val)
                            add(kuy, kuy - (Ny+1)*2 - 2,  -c_val)
                            add(kuy, kuy - (Ny+1)*2 + 2,   c_val)
                            if ix == 1 or ix == Nx - 1:
                                add(kuy, kux - (Ny+1)*2,      fac)
                                add(kuy, kux - (Ny+1)*2 + 2, -fac)
                                add(kuy, kux,                 -fac)
                                add(kuy, kux + 2,              fac)
                            else:
                                cf = cosa*(lam + G)/G/4
                                add(kuy, kux - (Ny+1)*2,      fac + cf)
                                add(kuy, kux - (Ny+1)*2 + 2, -fac + cf)
                                add(kuy, kux,                 -fac + cf)
                                add(kuy, kux + 2,              fac + cf)
                                add(kuy, kux - 2*(Ny+1)*2,    -cf)
                                add(kuy, kux - 2*(Ny+1)*2+2,  -cf)
                                add(kuy, kux + (Ny+1)*2,      -cf)
                                add(kuy, kux + (Ny+1)*2 + 2,  -cf)
                        elif use_coordinate_nonuniform_operator:
                            # (lambda+G) ux_xy at the uy node.  On a stretched
                            # grid the old compact four-point difference cannot
                            # be scaled by a single dx_loc/dy_loc: its ux nodes
                            # have different physical spans.  Evaluate the
                            # derivative at the actual staggered coordinates.
                            x_ux = nearest_three_point_stencil(g.x, g.xp[ix])
                            y_ux = nearest_three_point_stencil(g.yp, g.y[iy])
                            add_tensor_derivative(
                                kuy,
                                "ux",
                                g.x,
                                x_ux,
                                g.xp[ix],
                                1,
                                g.yp,
                                y_ux,
                                g.y[iy],
                                1,
                                scale * b2,
                            )

                            # MATLAB increment 2e: keep -c*ux_xx separate and
                            # evaluate it at xp[ix] from four ux columns.  The
                            # adjacent-boundary rows intentionally omit this
                            # wider contribution, matching build_LH.m.
                            if ix not in (1, Nx - 1):
                                x_indices = (ix - 2, ix - 1, ix, ix + 1)
                                weights = point_weights(
                                    g.x, g.xp[ix], x_indices, 2
                                )
                                coefficient = -cosa * b2 * dx_loc * dx_loc / 2.0
                                for ix_d, weight in zip(x_indices, weights):
                                    kux_0, _ = self._dofs(ix_d, iy, Ny)
                                    kux_1, _ = self._dofs(ix_d, iy + 1, Ny)
                                    add(kuy, kux_0, coefficient * weight)
                                    add(kuy, kux_1, coefficient * weight)
                        else:
                            # Unchanged angle-independent staggered ux_xy.
                            add(kuy, kux - (Ny+1)*2,      fac)
                            add(kuy, kux - (Ny+1)*2 + 2, -fac)
                            add(kuy, kux,                 -fac)
                            add(kuy, kux + 2,              fac)
                else:
                    # Neumann BC for ghost uy nodes at iy=Ny
                    add(kuy, kuy, 1)

                # ── ux equation (ix < Nx) ──────────────────────────────
                if ix < Nx:
                    dx_loc = dx_xux[ix]
                    dy_loc = dy_yux[iy]
                    top_ux_type, _ = self._horizontal_bc("top", "ux", ix)
                    bottom_ux_type, _ = self._horizontal_bc("bottom", "ux", ix)
                    r2 = dx_loc*dx_loc / dy_loc/dy_loc
                    r_lam = (lam + 2*G) / G
                    # A prescribed side displacement owns a side/traction
                    # corner.  This also gives ux and uy the same precedence.
                    if ix == 0 and p.bc.left.ux.type in (
                        BCType.FIXED, BCType.VELOCITY
                    ):
                        add(kux, kux, 1)
                    elif ix == Nx - 1 and p.bc.right.ux.type in (
                        BCType.FIXED, BCType.VELOCITY
                    ):
                        add(kux, kux, 1)
                    elif iy == 0 and fault_reaches_surface and ix == mid:
                        # Fault-line ghost above the free surface: zero
                        # curvature along the fault, not zero shear traction.
                        add(kux, kux, 1)
                        add(kux, kux + 2, -2)
                        add(kux, kux + 4, 1)
                    elif iy == 0: #top boundary (y=0 / free surface)
                        if top_ux_type in (BCType.FIXED, BCType.VELOCITY):
                            add(kux, kux, 1)
                        elif top_ux_type == BCType.FREE:
                            add(kux, kux, 1); add(kux, kux + 2, -1)
                        elif top_ux_type in (
                            BCType.TRACTION, BCType.TRACTION_FREE
                        ):
                            shear_scale = dx_loc / sina
                            add_horizontal_shear_traction(
                                kux, g.x[ix], g.y[0], shear_scale
                            )
                        else:
                            raise ValueError(f"Unknown BC type: {top_ux_type}")
                    elif (
                        iy == Ny
                        and fault_reaches_bottom
                        and ix == mid
                        and bottom_ux_type in (
                            BCType.TRACTION, BCType.TRACTION_FREE
                        )
                    ):
                        # Fault-line ghost below the deep boundary.  At this
                        # corner the fault-interface trace and the horizontal
                        # traction boundary meet, so assigning a generic shear
                        # traction row would differentiate across the fault's
                        # allowed tangential jump.  Mirror the free-surface
                        # closure: zero curvature along the fault constrains
                        # only the ghost value and imposes no corner traction.
                        y_indices = (Ny - 2, Ny - 1, Ny)
                        weights = point_weights(
                            g.yp, g.yp[Ny], y_indices, 2
                        )
                        # Preserve the dimensionless [1,-2,1] scaling on a
                        # uniform mesh while remaining linear-exact after y
                        # stretching.
                        scale = (g.yp[Ny] - g.yp[Ny - 1]) ** 2
                        for iy_d, weight in zip(y_indices, weights):
                            kux_d, _ = self._dofs(ix, iy_d, Ny)
                            add(kux, kux_d, scale * weight)
                    elif iy == Ny:
                        if bottom_ux_type in (BCType.FIXED, BCType.VELOCITY):
                            add(kux, kux, 1)
                            if is_california:
                                add(kux, kux - 2, 1)
                        elif bottom_ux_type == BCType.FREE:
                            add(kux, kux, 1); add(kux, kux - 2, -1)
                        elif bottom_ux_type in (
                            BCType.TRACTION, BCType.TRACTION_FREE
                        ):
                            shear_scale = dx_loc / sina
                            add_horizontal_shear_traction(
                                kux, g.x[ix], g.y[-1], shear_scale
                            )
                        else:
                            raise ValueError(f"Unknown BC type: {bottom_ux_type}")
                    elif ix == 0:
                        if p.bc.left.ux.type == BCType.FIXED or p.bc.left.ux.type == BCType.VELOCITY:
                            add(kux, kux, 1)
                        elif p.bc.left.ux.type == BCType.FREE:
                            add(kux, kux, 1); add(kux, kux + (Ny+1)*2, -1)
                        elif p.bc.left.ux.type in (
                            BCType.TRACTION, BCType.TRACTION_FREE
                        ):
                            normal_scale = dx_loc / G
                            add_vertical_normal_traction(
                                kux, g.x[0], g.yp[iy], normal_scale
                            )
                        else:
                            raise ValueError(f"BC type: {p.bc.left.ux.type} is not supported for left boundary yet.")
                    elif ix == Nx - 1:
                        if p.bc.right.ux.type == BCType.FIXED or p.bc.right.ux.type == BCType.VELOCITY:
                            add(kux, kux, 1)
                        elif p.bc.right.ux.type == BCType.FREE:
                            add(kux, kux, 1); add(kux, kux - (Ny+1)*2, -1)
                        elif p.bc.right.ux.type in (
                            BCType.TRACTION, BCType.TRACTION_FREE
                        ):
                            normal_scale = dx_loc / G
                            add_vertical_normal_traction(
                                kux, g.x[-1], g.yp[iy], normal_scale
                            )
                        else:
                            raise ValueError(f"BC type: {p.bc.right.ux.type} is not supported for right boundary yet.")
                    elif has_fault and is_vertical_fault and ix == mid:
                        # Preserve the mode-II row for any vertical fault.
                        # Replacing it with the recovered-normal row satisfies
                        # a local equality but destroys mirror decoupling.
                        dx_fault = dx_xux[ix]
                        dy_fault = dy_yux[iy]
                        h_minus = self._hxm_ux[ix]
                        h_plus = self._hxp_ux[ix]
                        ratio = (lam + 2 * G) / G
                        add(kux, kux, -dx_fault * ratio * (
                            1.0 / h_minus + 1.0 / h_plus
                        ))
                        add(kux, kux - (Ny+1)*2, dx_fault * ratio / h_minus)
                        add(kux, kux + (Ny+1)*2, dx_fault * ratio / h_plus)

                        coefficient = lam / G * dx_fault / dy_fault
                        add(kux, kuy, -coefficient)
                        add(kux, kuy + (Ny+1)*2, coefficient)
                        add(kux, kuy - 2, coefficient)
                        add(kux, kuy + (Ny+1)*2 - 2, -coefficient)
                    elif has_fault and ix == mid:
                        # Enforce equality of the fault-node normal tractions
                        # consumed by the friction law.  sigmaqs is cell
                        # centred, so use the same recovery as the stress path.
                        fault_row = kux
                        jl, jr = mid - 1, mid
                        dx_ux = np.diff(g.x)
                        dy_uy = np.diff(g.y)
                        dy_ux = np.diff(g.yp)
                        # This expression is in stress units.  Use the same
                        # local dx/G normalization as the original row.
                        fault_scale = dx_ux[jr] / G

                        for isigma, node_weight in sparse_row_entries(
                            recovery.sigma_centres_to_nodes, iy
                        ):
                            # (lambda+2G) ux_x
                            cx_l = node_weight * (lam + 2.0 * G) / dx_ux[jl]
                            add_ux(jl + 1, isigma + 1,  cx_l)
                            add_ux(jl,     isigma + 1, -cx_l)
                            cx_r = node_weight * (lam + 2.0 * G) / dx_ux[jr]
                            add_ux(jr + 1, isigma + 1, -cx_r)
                            add_ux(jr,     isigma + 1,  cx_r)

                            # lambda uy_y
                            cy = node_weight * lam / dy_uy[isigma]
                            add_uy(jl + 1, isigma + 1,  cy)
                            add_uy(jl + 1, isigma,     -cy)
                            add_uy(jr + 1, isigma + 1, -cy)
                            add_uy(jr + 1, isigma,      cy)

                            # -2G*cos(a)*mm_outer(ux_y).  The common central
                            # ux column cancels between adjacent cells.
                            cxy = -0.5 * G * cosa * node_weight
                            for iy_d in (isigma, isigma + 1):
                                wy = cxy / dy_ux[iy_d]
                                add_ux(jl, iy_d + 1,  wy)
                                add_ux(jl, iy_d,     -wy)
                                add_ux(jr + 1, iy_d + 1, -wy)
                                add_ux(jr + 1, iy_d,      wy)
                    else:
                        # Interior bulk
                        if self._is_uniform:
                            add(kux, kux, -2*r_lam - 2*r2)
                            add(kux, kux - (Ny+1)*2, r_lam)
                            add(kux, kux + (Ny+1)*2, r_lam)
                            add(kux, kux - 2, r2)
                            add(kux, kux + 2, r2)
                        else:
                            cxl, cxc, cxr, sx = self._second_derivative_weights(g.x, ix)
                            cyl, cyc, cyr, _ = self._second_derivative_weights(g.yp, iy)
                            add(kux, kux, sx * (r_lam * cxc + cyc))
                            add(kux, kux - (Ny+1)*2, sx * r_lam * cxl)
                            add(kux, kux + (Ny+1)*2, sx * r_lam * cxr)
                            add(kux, kux - 2, sx * cyl)
                            add(kux, kux + 2, sx * cyr)
                            dx_loc = np.sqrt(sx)
                            # Coordinate-aware mixed derivatives at the ux
                            # node (x[ix], yp[iy]).  The old terms below are
                            # retained only for a uniform mesh.
                            scale = sx
                            coordinate_scale = scale if use_coordinate_nonuniform_operator else 0.0
                            x_ux = three_point_stencil(Nx, ix)
                            y_ux = three_point_stencil(Ny + 1, iy)
                            b2 = (lam + G) / G
                            c3 = cosa * (lam + 3 * G) / G
                            # -c*(lambda+3G)/G ux_xy
                            add_tensor_derivative(kux, "ux", g.x, x_ux, g.x[ix],
                                                  1, g.yp, y_ux, g.yp[iy], 1,
                                                  -coordinate_scale * c3)
                        fac = 1/dy_loc*dx_loc*(lam + G)/G
                        if self._is_uniform:
                            c_val = cosa/dy_loc*dx_loc*(lam + 3*G)/G/4
                            add(kux, kux + (Ny+1)*2 - 2,   c_val)
                            add(kux, kux + (Ny+1)*2 + 2,  -c_val)
                            add(kux, kux - (Ny+1)*2 - 2,  -c_val)
                            add(kux, kux - (Ny+1)*2 + 2,   c_val)
                            if iy == 1 or iy == Ny - 1:
                                add(kux, kuy + (Ny+1)*2,      fac)
                                add(kux, kuy + (Ny+1)*2 - 2, -fac)
                                add(kux, kuy,                 -fac)
                                add(kux, kuy - 2,              fac)
                            else:
                                cf = cosa/dy_loc/dy_loc*dx_loc*dx_loc*(lam + G)/G/4
                                add(kux, kuy + (Ny+1)*2,        fac + cf)
                                add(kux, kuy + (Ny+1)*2 - 2,   -fac + cf)
                                add(kux, kuy,                   -fac + cf)
                                add(kux, kuy - 2,                fac + cf)
                                add(kux, kuy + (Ny+1)*2 + 2,   -cf)
                                add(kux, kuy + (Ny+1)*2 - 4,   -cf)
                                add(kux, kuy + 2,               -cf)
                                add(kux, kuy - 4,               -cf)
                        elif use_coordinate_nonuniform_operator:
                            # (lambda+G) uy_xy at the ux node, evaluated from
                            # the actual staggered coordinates.  Using the
                            # compact uniform-grid difference with local mean
                            # spacings creates a nonzero force for an exact
                            # quadratic equilibrium at stretch transitions.
                            x_uy = nearest_three_point_stencil(g.xp, g.x[ix])
                            y_uy = nearest_three_point_stencil(g.y, g.yp[iy])
                            add_tensor_derivative(
                                kux,
                                "uy",
                                g.xp,
                                x_uy,
                                g.x[ix],
                                1,
                                g.y,
                                y_uy,
                                g.yp[iy],
                                1,
                                scale * b2,
                            )

                            # MATLAB increment 2e: -c*uy_yy at yp[iy] from
                            # four uy rows, averaged across the two columns.
                            if iy not in (1, Ny - 1):
                                y_indices = (iy - 2, iy - 1, iy, iy + 1)
                                weights = point_weights(
                                    g.y, g.yp[iy], y_indices, 2
                                )
                                coefficient = -cosa * b2 * dx_loc * dx_loc / 2.0
                                for iy_d, weight in zip(y_indices, weights):
                                    _, kuy_0 = self._dofs(ix, iy_d, Ny)
                                    _, kuy_1 = self._dofs(ix + 1, iy_d, Ny)
                                    add(kux, kuy_0, coefficient * weight)
                                    add(kux, kuy_1, coefficient * weight)
                        else:
                            # Unchanged angle-independent staggered uy_xy.
                            add(kux, kuy + (Ny+1)*2,      fac)
                            add(kux, kuy + (Ny+1)*2 - 2, -fac)
                            add(kux, kuy,                 -fac)
                            add(kux, kuy - 2,              fac)
                else:
                    # Neumann BC for ghost ux nodes at ix=Nx
                    add(kux, kux, 1)

        LH = sparse.csr_matrix((vals, (rows, cols)), shape=(N, N))

        return LH

    def build_RH(self, dPdt: float, V: np.ndarray) -> np.ndarray:
        p, g = self.p, self.grid
        Nx, Ny = p.Nx, p.Ny
        G = p.G
        # Incremental effective-stress principle:
        # sigma'~ = sigma~ + alpha_B * Delta(P) * I.
        # The velocity formulation therefore uses alpha_B * dP/dt in every
        # pore-pressure forcing term, while the stored pore pressure remains
        # the physical (unscaled) pressure.
        effective_dPdt = p.alpha_B * dPdt
        sina, cosa = g.sina, g.cosa
        y = g.y
        mid = self._mid
        dx_xuy = self._dx_xuy
        dy_yuy = self._dy_yuy
        dx_xux = self._dx_xux
        dy_yux = self._dy_yux
        RH = self._rh
        RH.fill(0.0)

        is_lab = self._case_type == "lab"
        is_california = self._case_type == "california"
        is_groningen = self._case_type == "groningen"
        has_fault = p.fault_mode is not FaultMode.NONE

        top_uy_indices = self._ix_uy_y_boundaries
        bottom_uy_indices = self._ix_uy_y_boundaries
        top_ux_indices = self._ix_ux_all
        bottom_ux_indices = self._ix_ux_all
        if has_fault and p.fault_reaches_surface:
            top_uy_indices = top_uy_indices[
                (top_uy_indices != mid) & (top_uy_indices != mid + 1)
            ]
            top_ux_indices = top_ux_indices[top_ux_indices != mid]
        if has_fault and p.fault_reaches_bottom:
            bottom_uy_indices = bottom_uy_indices[
                (bottom_uy_indices != mid) & (bottom_uy_indices != mid + 1)
            ]
            bottom_ux_indices = bottom_ux_indices[bottom_ux_indices != mid]

        # --- uy block (exact branch priority) ---
        if p.bc.left.uy.type == BCType.VELOCITY:
            factor = 2.0 if is_california else 1.0
            RH[self._kuy[:, 0]] = factor * p.bc.left.uy.value
        elif p.bc.left.uy.type == BCType.TRACTION:
            RH[self._kuy[:, 0]] = (
                -dx_xuy[0] / G * p.bc.left.uy.value
            )
        if p.bc.right.uy.type == BCType.VELOCITY:
            factor = 2.0 if is_california else 1.0
            RH[self._kuy[:, Nx]] = factor * p.bc.right.uy.value
        elif p.bc.right.uy.type == BCType.TRACTION:
            RH[self._kuy[:, Nx]] = (
                dx_xuy[-1] / G * p.bc.right.uy.value
            )

        if self._has_horizontal_override("top", "uy"):
            for ix in self._ix_uy_y_boundaries:
                if has_fault and p.fault_reaches_surface and ix in (mid, mid + 1):
                    continue
                bc_type, value = self._horizontal_bc("top", "uy", ix)
                if bc_type == BCType.VELOCITY:
                    RH[self._kuy[0, ix]] = value
                elif bc_type == BCType.TRACTION:
                    RH[self._kuy[0, ix]] = -dx_xuy[ix] / G * value
        else:
            if p.bc.top.uy.type == BCType.VELOCITY:
                if is_lab and has_fault:
                    RH[self._kuy[0, mid + 1:Nx]] = p.bc.top.uy.value
                else:
                    RH[self._kuy[0, self._ix_uy_y_boundaries]] = p.bc.top.uy.value
            elif p.bc.top.uy.type == BCType.TRACTION:
                RH[self._kuy[0, top_uy_indices]] = (
                    -dx_xuy[top_uy_indices] / G * p.bc.top.uy.value
                )

        if self._has_horizontal_override("bottom", "uy"):
            for ix in self._ix_uy_y_boundaries:
                bc_type, value = self._horizontal_bc("bottom", "uy", ix)
                if has_fault and p.fault_reaches_bottom and (
                    ix == mid
                    or (
                        ix == mid + 1
                        and bc_type in (BCType.TRACTION, BCType.TRACTION_FREE)
                    )
                ):
                    continue
                if bc_type == BCType.VELOCITY:
                    RH[self._kuy[Ny - 1, ix]] = value
                elif bc_type == BCType.TRACTION:
                    RH[self._kuy[Ny - 1, ix]] = dx_xuy[ix] / G * value
        else:
            if p.bc.bottom.uy.type == BCType.VELOCITY:
                if is_lab and has_fault:
                    RH[self._kuy[Ny - 1, mid + 1:Nx]] = p.bc.bottom.uy.value
                elif is_california and has_fault:
                    # The two duplicated fault-face uy nodes are mid (left) and
                    # mid+1 (right).  Both receive the far-field plate rate.
                    RH[self._kuy[Ny - 1, 1:mid + 1]] = -p.bc.bottom.uy.value
                    RH[self._kuy[Ny - 1, mid + 1:Nx]] = p.bc.bottom.uy.value
                else:
                    RH[self._kuy[Ny - 1, self._ix_uy_y_boundaries]] = p.bc.bottom.uy.value
            elif p.bc.bottom.uy.type == BCType.TRACTION:
                RH[self._kuy[Ny - 1, bottom_uy_indices]] = (
                    dx_xuy[bottom_uy_indices] / G * p.bc.bottom.uy.value
                )

        iy_int = self._iy_int
        if has_fault:
            RH[self._kuy[iy_int, mid]] = V[iy_int]
            if p.fault_reaches_surface:
                RH[self._kuy[0, mid]] = V[0]
            if p.fault_reaches_bottom:
                RH[self._kuy[Ny - 1, mid]] = V[Ny - 1]

        if is_groningen:
            y_int = y[iy_int]
            dy_uy_int = dy_yuy[iy_int]

            mask_850 = y_int == 850
            mask_1050 = y_int == 1050
            mask_800 = y_int == 800
            mask_1000 = y_int == 1000

            if np.any(mask_850):
                for iy, dy_loc in zip(iy_int[mask_850], dy_uy_int[mask_850]):
                    ix = self._ix_uy_right
                    RH[self._kuy[iy, ix]] = effective_dPdt / dy_loc * dx_xuy[ix] * dx_xuy[ix] / G * sina
            if np.any(mask_1050):
                for iy, dy_loc in zip(iy_int[mask_1050], dy_uy_int[mask_1050]):
                    ix = self._ix_uy_right
                    RH[self._kuy[iy, ix]] = -effective_dPdt / dy_loc * dx_xuy[ix] * dx_xuy[ix] / G * sina
            if np.any(mask_800):
                for iy, dy_loc in zip(iy_int[mask_800], dy_uy_int[mask_800]):
                    ix = self._ix_uy_left
                    RH[self._kuy[iy, ix]] = effective_dPdt / dy_loc * dx_xuy[ix] * dx_xuy[ix] / G * sina
            if np.any(mask_1000):
                for iy, dy_loc in zip(iy_int[mask_1000], dy_uy_int[mask_1000]):
                    ix = self._ix_uy_left
                    RH[self._kuy[iy, ix]] = -effective_dPdt / dy_loc * dx_xuy[ix] * dx_xuy[ix] / G * sina

        # --- ux block (exact branch priority) ---
        if self._has_horizontal_override("top", "ux"):
            for ix in self._ix_ux_all:
                if (
                    (ix == 0 and p.bc.left.ux.type in (BCType.FIXED, BCType.VELOCITY))
                    or (
                        ix == Nx - 1
                        and p.bc.right.ux.type in (BCType.FIXED, BCType.VELOCITY)
                    )
                    or (has_fault and p.fault_reaches_surface and ix == mid)
                ):
                    continue
                bc_type, value = self._horizontal_bc("top", "ux", ix)
                if bc_type == BCType.VELOCITY:
                    RH[self._kux[0, ix]] = value
                elif bc_type == BCType.TRACTION:
                    RH[self._kux[0, ix]] = -dx_xux[ix] / G * value
        else:
            if p.bc.top.ux.type == BCType.VELOCITY:
                RH[self._kux[0, self._ix_ux_all]] = p.bc.top.ux.value
            elif p.bc.top.ux.type == BCType.TRACTION:
                RH[self._kux[0, top_ux_indices]] = (
                    -dx_xux[top_ux_indices] / G * p.bc.top.ux.value
                )

        if self._has_horizontal_override("bottom", "ux"):
            for ix in self._ix_ux_all:
                bc_type, value = self._horizontal_bc("bottom", "ux", ix)
                if (
                    (ix == 0 and p.bc.left.ux.type in (BCType.FIXED, BCType.VELOCITY))
                    or (
                        ix == Nx - 1
                        and p.bc.right.ux.type in (BCType.FIXED, BCType.VELOCITY)
                    )
                    or (
                        has_fault
                        and p.fault_reaches_bottom
                        and ix == mid
                        and bc_type in (BCType.TRACTION, BCType.TRACTION_FREE)
                    )
                ):
                    continue
                if bc_type == BCType.VELOCITY:
                    RH[self._kux[Ny, ix]] = value
                elif bc_type == BCType.TRACTION:
                    RH[self._kux[Ny, ix]] = dx_xux[ix] / G * value
        else:
            if p.bc.bottom.ux.type == BCType.VELOCITY:
                if is_california: #TODO: should be removed later, as it is not used
                    RH[self._kux[Ny, :mid]] = -p.bc.bottom.ux.value
                    RH[self._kux[Ny, mid + 1:]] = p.bc.bottom.ux.value
                else:
                    RH[self._kux[Ny, self._ix_ux_all]] = p.bc.bottom.ux.value
            elif p.bc.bottom.ux.type == BCType.TRACTION:
                RH[self._kux[Ny, bottom_ux_indices]] = (
                    dx_xux[bottom_ux_indices] / G * p.bc.bottom.ux.value
                )

        if p.bc.left.ux.type == BCType.VELOCITY:
            RH[self._kux[:, 0]] = p.bc.left.ux.value
        elif p.bc.left.ux.type == BCType.TRACTION:
            RH[self._kux[1:Ny, 0]] = (
                -dx_xux[0] / G * p.bc.left.ux.value
            )
        if p.bc.right.ux.type == BCType.VELOCITY:
            RH[self._kux[:, Nx - 1]] = p.bc.right.ux.value
        elif p.bc.right.ux.type == BCType.TRACTION:
            RH[self._kux[1:Ny, Nx - 1]] = (
                dx_xux[-1] / G * p.bc.right.ux.value
            )

        if is_groningen:
            y_int = y[iy_int]
            dx_mid = dx_xux[mid]
            RH[self._kux[iy_int[(y_int > 800) & (y_int <= 850)], mid]] = -effective_dPdt * dx_mid / G
            RH[self._kux[iy_int[(y_int > 1000) & (y_int <= 1050)], mid]] = effective_dPdt * dx_mid / G

            dy_ux_int = dy_yux[iy_int]
            mask_1050 = y_int == 1050
            mask_1000 = y_int == 1000
            mask_850 = y_int == 850
            mask_800 = y_int == 800

            if np.any(mask_1050):
                for iy, dy_loc in zip(iy_int[mask_1050], dy_ux_int[mask_1050]):
                    ix = self._ix_ux_right
                    RH[self._kux[iy, ix]] = effective_dPdt / dy_loc * dx_xux[ix] * dx_xux[ix] / G * sina * cosa
            if np.any(mask_1000):
                for iy, dy_loc in zip(iy_int[mask_1000], dy_ux_int[mask_1000]):
                    ix = self._ix_ux_left
                    RH[self._kux[iy, ix]] = effective_dPdt / dy_loc * dx_xux[ix] * dx_xux[ix] / G * sina * cosa
            if np.any(mask_850):
                for iy, dy_loc in zip(iy_int[mask_850], dy_ux_int[mask_850]):
                    ix = self._ix_ux_right
                    RH[self._kux[iy, ix]] = -effective_dPdt / dy_loc * dx_xux[ix] * dx_xux[ix] / G * sina * cosa
            if np.any(mask_800):
                for iy, dy_loc in zip(iy_int[mask_800], dy_ux_int[mask_800]):
                    ix = self._ix_ux_left
                    RH[self._kux[iy, ix]] = -effective_dPdt / dy_loc * dx_xux[ix] * dx_xux[ix] / G * sina * cosa
        return RH
