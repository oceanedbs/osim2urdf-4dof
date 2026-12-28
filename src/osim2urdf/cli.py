"""Command-line interface: ``osim2urdf <command> ...``."""
from __future__ import annotations

import argparse
from pathlib import Path


MESH_HELP = "OpenSim Geometry folder; repeat to search several folders in order"
CONFIG_HELP = "YAML model config, or a built-in name (default: rajagopal_4dof)"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="osim2urdf", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("convert", help="OpenSim .osim -> full-body URDF")
    c.add_argument("input_model", type=Path)
    c.add_argument("output_model", type=Path)
    c.add_argument("--mesh-dir", type=Path, required=True, action="append", help=MESH_HELP)

    s = sub.add_parser("single-leg", help="merge L/R legs into one centred leg, re-root at the foot")
    s.add_argument("input_urdf", type=Path)
    s.add_argument("output_urdf", type=Path)
    s.add_argument("--mesh-dir", type=Path, required=True, action="append", help=MESH_HELP)
    s.add_argument("--config", default=None, help=CONFIG_HELP)
    s.add_argument("--lateral-axis", choices=["x", "y", "z"], default=None,
                   help="Left-right axis of the input URDF (overrides the config).")
    s.add_argument("--keep-one-leg-mass", action="store_true", default=None,
                   help="Keep single-side masses instead of merging left+right masses.")

    r = sub.add_parser("reduce", help="reduce the foot-rooted single-leg URDF to 4 DoF")
    r.add_argument("input_urdf", type=Path)
    r.add_argument("output_urdf", type=Path)
    r.add_argument("--markers-csv", type=Path, default=None,
                   help="CSV with foot markers used to size the foot support box.")
    r.add_argument("--config", default=None, help=CONFIG_HELP)
    r.add_argument("--target-link", default=None)
    r.add_argument("--keep-movable-joints", nargs="+", default=None)
    r.add_argument("--keep-extra-joints", nargs="*", default=None)
    r.add_argument("--rename-joints", action="store_true", default=None)
    r.add_argument("--no-com-split", dest="add_com_split", action="store_false", default=None,
                   help="Do not split the lumped upper body at its COM height.")

    a = sub.add_parser("align-axes", help="align joint axes with world directions (config: align_axes)")
    a.add_argument("input_urdf", type=Path)
    a.add_argument("output_urdf", type=Path)
    a.add_argument("--config", default=None, help=CONFIG_HELP)

    k = sub.add_parser("compare", help="print joint frames of an .osim and a URDF side by side")
    k.add_argument("osim", type=Path)
    k.add_argument("urdf", type=Path)

    m = sub.add_parser("check", help="mass and COM of an .osim and URDFs (common reference link)")
    m.add_argument("osim", type=Path)
    m.add_argument("urdfs", type=Path, nargs="+")
    m.add_argument("--ref-link", default="pelvis", help="frame the COM is expressed in (default: pelvis)")

    g = sub.add_parser("plot-com", help="plot the COM of several URDFs (first one = baseline)")
    g.add_argument("urdfs", type=Path, nargs="+")
    g.add_argument("-o", "--output", type=Path, required=True, help="figure to write (.png, .pdf, .svg)")
    g.add_argument("--labels", nargs="+", default=None, help="one label per URDF (default: file names)")
    g.add_argument("--ref-link", default="pelvis", help="frame the COM is expressed in (default: pelvis)")
    g.add_argument("--ankle-links", nargs="+", default=None,
                   help="ankle = mean origin of those present (default: talus_c talus_r talus_l)")

    h = sub.add_parser("plot-com-angles",
                       help="plot the COM of several URDFs against each movable joint's angle")
    h.add_argument("urdfs", type=Path, nargs="+")
    h.add_argument("-o", "--output", type=Path, required=True, help="figure to write (.png, .pdf, .svg)")
    h.add_argument("--labels", nargs="+", default=None, help="one label per URDF (default: file names)")
    h.add_argument("--max-angle", type=float, default=20.0, help="sweep from -A to +A degrees (default: 20)")
    h.add_argument("--config", default=None, help=CONFIG_HELP)

    f = sub.add_parser("run", help="full pipeline .osim -> 4-DoF URDF")
    f.add_argument("osim", type=Path)
    f.add_argument("out_dir", type=Path)
    f.add_argument("--mesh-dir", type=Path, required=True, action="append", help=MESH_HELP)
    f.add_argument("--markers-csv", type=Path, default=None)
    f.add_argument("--config", default=None, help=CONFIG_HELP)
    f.add_argument("--name", default=None, help="Prefix of output files (default: .osim stem)")
    return p


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    config = None
    if hasattr(args, "config"):
        from .config import load_config
        config = load_config(args.config)

    if args.command == "convert":
        from .convert import osim_to_urdf
        osim_to_urdf(args.input_model, args.output_model, mesh_dir=args.mesh_dir)
    elif args.command == "single-leg":
        from .single_leg import merge_legs
        merge_legs(args.input_urdf, args.output_urdf, mesh_dir=args.mesh_dir, config=config,
                   lateral_axis=args.lateral_axis, keep_one_leg_mass=args.keep_one_leg_mass)
    elif args.command == "reduce":
        from .reduce import reduce_urdf
        reduce_urdf(args.input_urdf, args.output_urdf, markers_csv=args.markers_csv, config=config,
                    target_link=args.target_link, keep_movable_joints=args.keep_movable_joints,
                    keep_extra_joints=args.keep_extra_joints, rename_joints=args.rename_joints,
                    add_com_split=args.add_com_split)
    elif args.command == "align-axes":
        from .axes import align_joint_axes
        align_joint_axes(args.input_urdf, args.output_urdf, config.align_axes)
    elif args.command == "compare":
        from .validation.compare_joints import main as compare
        compare(str(args.osim), str(args.urdf))
    elif args.command == "check":
        from .validation.mass_com import report
        print(report(args.osim, args.urdfs, ref_link=args.ref_link))
    elif args.command == "plot-com":
        from .validation.plot_com import ANKLE_LINKS, plot_com
        print("Saved:", plot_com(args.urdfs, args.output, labels=args.labels, ref_link=args.ref_link,
                                 ankle_links=args.ankle_links or ANKLE_LINKS))
    elif args.command == "plot-com-angles":
        from .validation.plot_com_angles import plot_com_angles
        print("Saved:", plot_com_angles(args.urdfs, args.output, labels=args.labels,
                                        max_angle=args.max_angle, config=config))
    elif args.command == "run":
        from .pipeline import run
        run(args.osim, args.out_dir, mesh_dir=args.mesh_dir,
            markers_csv=args.markers_csv, name=args.name, config=config)


if __name__ == "__main__":
    main()
