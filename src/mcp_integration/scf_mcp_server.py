"""SCF Business Server.

Exposes two read-only tools over the official MCP Python SDK. The tools call
``ScfBusinessService`` and do not contain a second copy of the invoice rules.

Run this file as a stdio server from the project root:

    python -m src.mcp_integration.scf_mcp_server

``mcp dev`` and ``mcp run`` load the file by path. The project root is added
to ``sys.path`` so ``src`` still imports in that case.
"""

import sys
from pathlib import Path
from typing import Annotated

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_root = str(_PROJECT_ROOT)
if _root not in sys.path:
    sys.path.insert(0, _root)

from src.mcp_integration.scf_service import (  # noqa: E402
    MAX_SUPPLIER_ID_LENGTH,
    SUPPLIER_ID_PATTERN,
    ScfDataError,
    SupplierIdentifierError,
    default_service,
)


SERVER_NAME = "SCF Business Server"

mcp = MCPServer(
    SERVER_NAME,
    instructions=(
        "Read-only synthetic supply-chain finance lookups. "
        "Tools advertised here are not authorized until an agent harness "
        "allowlist permits them. This server cannot take payment or change records."
    ),
    version="0.1.0",
)

_READ_ONLY = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)

SupplierId = Annotated[
    str,
    Field(
        min_length=1,
        max_length=MAX_SUPPLIER_ID_LENGTH,
        pattern=SUPPLIER_ID_PATTERN,
        description=(
            "Supplier identifier. One to 64 characters: letters, digits, "
            "hyphens, and underscores, starting with a letter or digit."
        ),
    ),
]


class InvoiceView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    invoice_id: str
    supplier_id: str
    amount: int
    currency: str
    status: str
    days_overdue: int


class SupplierInvoiceReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    supplier_id: str
    total_invoices: int
    invoices: list[InvoiceView]


class OverdueExposureReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    supplier_id: str
    overdue_invoice_count: int
    overdue_amount: int
    currency: str
    invoices: list[InvoiceView]


# The MCP CLI loads this file as a standalone module. Rebuild so the return
# models keep a concrete output schema in that loader as well as the package.
InvoiceView.model_rebuild()
SupplierInvoiceReport.model_rebuild()
OverdueExposureReport.model_rebuild()


def _lookup(method_name: str, supplier_id: str) -> dict:
    method = getattr(default_service, method_name)
    try:
        return method(supplier_id)
    except SupplierIdentifierError as exc:
        raise ToolError(str(exc)) from exc
    except ScfDataError as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool(annotations=_READ_ONLY)
def get_supplier_invoices(supplier_id: SupplierId) -> SupplierInvoiceReport:
    """Read-only list of the synthetic invoices that belong to one supplier.

    Unknown suppliers return an empty list. Records for every other supplier
    stay out of the result. This tool does not modify the invoice book.
    """
    payload = _lookup("get_supplier_invoices", supplier_id)
    return SupplierInvoiceReport.model_validate(payload)


@mcp.tool(annotations=_READ_ONLY)
def get_overdue_exposure(supplier_id: SupplierId) -> OverdueExposureReport:
    """Read-only overdue count, amount, and invoices for one supplier.

    Only invoices with status OVERDUE are included. Unknown suppliers return
    a zero exposure in the book currency. This tool does not collect payment.
    """
    payload = _lookup("get_overdue_exposure", supplier_id)
    return OverdueExposureReport.model_validate(payload)


def main() -> None:
    """Serve the SCF tools on stdio. The host owns both pipes."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
