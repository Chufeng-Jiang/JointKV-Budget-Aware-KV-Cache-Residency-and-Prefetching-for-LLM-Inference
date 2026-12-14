def main():
    import hashlib
    import json
    import zipfile
    from pathlib import Path

    from jointkv.tools.provenance import algorithm_digest

    paths = sorted(
        p
        for directory in ("src", "scripts", "tests", "configs")
        for p in Path(directory).rglob("*")
        if p.is_file() and p.suffix in {".py", ".inc", ".sh", ".yaml", ".json"}
    )
    paths.extend(
        map(
            Path,
            ["README.md", "pyproject.toml", "pytest.ini", "requirements.txt", "requirements.lock"],
        )
    )
    manifest = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    Path("results/code-manifest.json").write_text(json.dumps(manifest, indent=2))
    with zipfile.ZipFile("results/source-snapshot.zip", "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            z.write(p)
        if Path("results/transformers.patch").is_file():
            z.write("results/transformers.patch")
    print("Saved", len(paths), "source files")

    core = algorithm_digest()
    versions = Path("results/source_versions")
    versions.mkdir(exist_ok=True)
    (versions / ("algorithm-" + core + ".zip")).write_bytes(
        Path("results/source-snapshot.zip").read_bytes()
    )


if __name__ == "__main__":
    main()
