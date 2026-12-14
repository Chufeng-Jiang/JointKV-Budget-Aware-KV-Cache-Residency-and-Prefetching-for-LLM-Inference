def main():
    import hashlib
    import json
    import subprocess

    from jointkv.tools.provenance import ROOT as root

    target = root / "vendor/transformers/src/transformers/cache_utils.py"
    marker = "\n# JOINTKV_EXTENSION_BEGIN\n"
    original = target.read_text().split(marker)[0]
    extension = (root / "src/jointkv/integration/cache_impl.py.inc").read_text()
    target.write_text(original + marker + extension)
    revision = subprocess.check_output(
        ["git", "-C", str(root / "vendor/transformers"), "rev-parse", "HEAD"], text=True
    ).strip()
    (root / "results/transformers_source.json").write_text(
        json.dumps(
            {
                "upstream_revision": revision,
                "upstream_version": "4.57.3",
                "original_sha256": hashlib.sha256(original.encode()).hexdigest(),
                "extension_sha256": hashlib.sha256(extension.encode()).hexdigest(),
            },
            indent=2,
        )
    )
    print("Patched", target)


if __name__ == "__main__":
    main()
