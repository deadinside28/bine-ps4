{ pkgs ? import <nixpkgs> {} }:
pkgs.mkShell {
  packages = with pkgs; [
    gcc cmake ninja python3 zydis
    llvmPackages_21.llvm llvmPackages_21.lld qemu-user
  ];
}
