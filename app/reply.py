"""
Tentative reply to the customer, built from templates and the rules' decisions.

The reply is NOT written by the AI on purpose: it states warranty status,
priority and response times, which are commitments. Templates guarantee it
only says what the rules decided. It is always a draft for a person to review.
"""
from __future__ import annotations

from .rules import TECHNICAL, Decision
from .verify import Verified

PRIORITY_NAME = {
    "en": {1: "P1 - critical", 2: "P2 - high", 3: "P3 - normal", 4: "P4 - low"},
    "es": {1: "P1 - crítica", 2: "P2 - alta", 3: "P3 - normal", 4: "P4 - baja"},
}

ASK = {
    "en": {
        "serial_number": "the serial number (on the rating plate of the unit)",
        "product_model": "the product model (for example HPU-220 or GP-45)",
        "production_impact": "whether production is stopped, running slower, or not affected",
        "site_location": "the site where the equipment is installed",
        "order_reference": "your purchase or sales order reference",
        "contact_phone": "a phone number where our technician can reach you",
    },
    "es": {
        "serial_number": "el número de serie (en la placa de características del equipo)",
        "product_model": "el modelo del producto (por ejemplo HPU-220 o GP-45)",
        "production_impact": "si la producción está parada, va más lenta o no está afectada",
        "site_location": "la ubicación donde está instalado el equipo",
        "order_reference": "la referencia de su pedido",
        "contact_phone": "un teléfono en el que nuestro técnico pueda localizarle",
    },
}

TEAM_ES = {"Field Service": "Servicio Técnico de Campo", "Application Engineering": "Ingeniería de Aplicaciones",
           "Parts Desk": "Recambios", "Commissioning": "Puesta en Marcha", "Customer Service": "Atención al Cliente"}

MONTHS_ES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
             "septiembre", "octubre", "noviembre", "diciembre"]


def _date(d, lang: str) -> str:
    if lang == "es":
        return f"{d.day} de {MONTHS_ES[d.month - 1]} de {d.year}"
    return d.strftime("%d %B %Y").lstrip("0")


def _datetime(dt, lang: str) -> str:
    return f"{_date(dt, lang)}, {dt:%H:%M}"


def build_reply(ticket_id: str, subject: str, v: Verified, d: Decision) -> tuple[str, str]:
    """Returns (subject, body) of the draft reply."""
    lang = "es" if v.language == "es" else "en"
    name = (v.value("contact_name") or "").split()[0] if v.value("contact_name") else None
    model = d.sale.product_model if d.sale else v.value("product_model")
    serial = v.value("serial_number")
    summary = v.value("issue_summary")
    # Warranty is only mentioned for repairs, never for parts, installation or documents.
    show_warranty = v.value("issue_category") in TECHNICAL

    if lang == "es":
        lines = [f"Estimado/a {name}," if name else "Estimado/a cliente,", "",
                 f"Gracias por contactar con el servicio técnico de Vellmar Hydraulics. Hemos registrado su solicitud con el número {ticket_id}.", ""]
        if model or serial:
            lines.append("Equipo: " + " · ".join(x for x in [model, f"n.º de serie {serial}" if serial else None] if x))
        lines += [f"Prioridad: {PRIORITY_NAME['es'][d.priority]}",
                  f"Nuestro equipo de {TEAM_ES.get(d.team, d.team)} se pondrá en contacto con usted antes del {_datetime(d.response_due, 'es')}.", ""]
        if d.warranty_status == "serial_not_found":
            lines += [f"No encontramos el número de serie {serial} en nuestros registros. ¿Podría comprobarlo en la placa del equipo?", ""]
        elif d.warranty_status == "erp_mismatch":
            lines += ["Necesitamos confirmar los datos de este equipo en nuestros registros; nuestro equipo se pondrá en contacto con usted.", ""]
        elif show_warranty and d.warranty_status == "in_warranty":
            lines += [f"Según nuestros registros, este equipo está en garantía hasta el {_date(d.warranty_until, 'es')}.", ""]
        elif show_warranty and d.warranty_status == "expired":
            lines += [f"Según nuestros registros, la garantía de este equipo finalizó el {_date(d.warranty_until, 'es')}. "
                      "Cualquier reparación se presupuestará antes de empezar.", ""]
        if d.service_contract == "Premium":
            lines += ["Su contrato de servicio Premium se aplicará a esta solicitud.", ""]
        if d.missing_required:
            lines.append("Para poder ayudarle cuanto antes, le agradeceríamos que nos indicara:")
            lines += [f"  - {ASK['es'][k]}" for k in d.missing_required if k in ASK["es"]]
            lines.append("")
        lines += ["Un saludo,", "Servicio Técnico", "Vellmar Hydraulics"]
        return f"Re: {subject} [{ticket_id}]", "\n".join(lines)

    lines = [f"Dear {name}," if name else "Dear customer,", "",
             f"Thank you for contacting Vellmar Hydraulics service. We have registered your request as ticket {ticket_id}.", ""]
    if summary:
        lines.append(f"Summary: {summary}")
    if model or serial:
        lines.append("Equipment: " + " · ".join(x for x in [model, f"serial {serial}" if serial else None] if x))
    lines += [f"Priority: {PRIORITY_NAME['en'][d.priority]}",
              f"Our {d.team} team will contact you by {_datetime(d.response_due, 'en')}.", ""]
    if d.warranty_status == "serial_not_found":
        lines += [f"We could not find serial number {serial} in our records. Could you please check it against the rating plate?", ""]
    elif d.warranty_status == "erp_mismatch":
        lines += ["We need to confirm the details of this unit in our records; our team will contact you.", ""]
    elif show_warranty and d.warranty_status == "in_warranty":
        lines += [f"According to our records, this unit is under warranty until {_date(d.warranty_until, 'en')}.", ""]
    elif show_warranty and d.warranty_status == "expired":
        lines += [f"According to our records, the warranty for this unit ended on {_date(d.warranty_until, 'en')}. "
                  "Any repair will be quoted before work starts.", ""]
    if d.service_contract == "Premium":
        lines += ["Your Premium service contract applies to this request.", ""]
    if d.missing_required:
        lines.append("To help us act quickly, please reply with:")
        lines += [f"  - {ASK['en'][k]}" for k in d.missing_required if k in ASK["en"]]
        lines.append("")
    lines += ["Kind regards,", "Service Department", "Vellmar Hydraulics"]
    return f"Re: {subject} [{ticket_id}]", "\n".join(lines)
