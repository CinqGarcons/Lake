"""Generate Python modules from the coordinator protobuf definition."""

# This script allows for associated Python protobuf files to be built at build time and ignored by git.

from pathlib import Path

from grpc_tools import protoc

BASE = Path(__file__).resolve().parents[2]
COORDINATOR = BASE / "coordinator"
PROTO = BASE / "proto" / "coordination.proto"
OUTPUT = COORDINATOR / "src" / "lake"

result = protoc.main(
    [
        "grpc_tools.protoc",
        f"--proto_path={PROTO.parent}",
        f"--python_out={OUTPUT}",
        f"--pyi_out={OUTPUT}",
        f"--grpc_python_out={OUTPUT}",
        str(PROTO),
    ]
)
if result != 0:
    raise SystemExit(result)

pb2 = OUTPUT / "coordination_pb2.py"
source = pb2.read_text()
generated_module = "BuildTopDescriptorsAndMessages(DESCRIPTOR, 'coordination_pb2', _globals)"
package_module = "BuildTopDescriptorsAndMessages(DESCRIPTOR, 'lake.coordination_pb2', _globals)"
if generated_module not in source:
    raise RuntimeError(f"Expected generated module declaration in {pb2}")
pb2.write_text(source.replace(generated_module, package_module))

grpc_module = OUTPUT / "coordination_pb2_grpc.py"
source = grpc_module.read_text()
generated_import = "import coordination_pb2 as coordination__pb2"
package_import = "from lake import coordination_pb2 as coordination__pb2"
if generated_import not in source:
    raise RuntimeError(f"Expected generated module import in {grpc_module}")
source = source.replace(generated_import, package_import)
pyright_directive = "# pyright: reportAttributeAccessIssue=false\n"
if not source.startswith(pyright_directive):
    source = pyright_directive + source
grpc_module.write_text(source)
