# -*- mode: python ; coding: utf-8 -*-

from PyInstaller.utils.hooks import collect_all


def collect_bundle(package_name):
    datas, binaries, hiddenimports = collect_all(package_name)
    return datas, binaries, hiddenimports


datas = [(".env", ".")]
binaries = []
hiddenimports = []

for package in [
    "langchain",
    "langchain_core",
    "langchain_community",
    "langgraph",
    "psycopg",
    "redis",
    "tavily",
    "dotenv",
]:
    pkg_datas, pkg_binaries, pkg_hiddenimports = collect_bundle(package)
    datas += pkg_datas
    binaries += pkg_binaries
    hiddenimports += pkg_hiddenimports


a = Analysis(
    ["main_1.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="xiaozhi",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="xiaozhi",
)
