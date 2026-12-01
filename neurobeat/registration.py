"""Registration: provenance packet and draft XML compliance report.

There is no public API that auto-registers a sound recording with the
USPTO or WIPO, and the article's `uspto`/`wipo` imports are not real
packages. This module therefore writes a local provenance packet
(SHA-256 of the audio, quantum-derived tag, title, creators, timestamp,
measured metrics) and a draft XML report in the article's shape, with
measured values only. It never returns a registration number and never
claims one was obtained. Filing anything with a real agency is a human
step, outside v1. The Provenance Ledger is the sibling system where
such a packet would be recorded.
"""

from __future__ import annotations

import hashlib
import json
import os
import xml.etree.ElementTree as ET
from datetime import datetime, timezone


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_provenance_packet(
    audio_path: str,
    title: str,
    creators: list[str],
    quantum_tag: str,
    metrics: dict,
    midi_path: str | None = None,
) -> dict:
    """Build the provenance packet for a finished composition.

    The SHA-256 of the audio is the integrity anchor; the quantum tag
    is a derived tag from the quantum stage, not a cryptographic
    signature. Every metric in the packet must be a measured value
    from the run that produced the audio.
    """
    packet = {
        "schema": "neurobeat-provenance/1.0",
        "title": title,
        "creators": list(creators),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "audio": {
            "file": os.path.basename(audio_path),
            "sha256": sha256_file(audio_path),
            "bytes": os.path.getsize(audio_path),
        },
        "quantum_tag": quantum_tag,
        "metrics": dict(metrics),
        "registration": {
            "status": "not-filed",
            "note": "Local provenance packet only. No USPTO or WIPO "
            "registration was requested or obtained; filing is a human step.",
        },
    }
    if midi_path is not None:
        packet["midi"] = {
            "file": os.path.basename(midi_path),
            "sha256": sha256_file(midi_path),
        }
    return packet


def write_provenance_packet(packet: dict, path: str) -> str:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(packet, handle, indent=2, sort_keys=True)
    return path


def verify_provenance_packet(packet: dict, audio_path: str) -> bool:
    """Re-hash the audio file and compare with the packet's recorded hash."""
    return packet.get("audio", {}).get("sha256") == sha256_file(audio_path)


def build_xml_report(packet: dict, measured: dict, unmeasured: list[str]) -> str:
    """Build the draft XML compliance report in the article's shape.

    Only values in `measured` appear as numbers. Every field in
    `unmeasured` appears with the literal value "unmeasured". The
    report is labeled draft throughout, and it carries no compliance
    verdict: a verdict is a human or agency judgment, not a function
    return.
    """
    root = ET.Element("neurobeat_report")
    root.set("status", "draft")
    root.set("schema", "neurobeat-compliance-draft/1.0")

    title = ET.SubElement(root, "title")
    title.text = packet["title"]
    creators = ET.SubElement(root, "creators")
    creators.text = ", ".join(packet["creators"])
    created = ET.SubElement(root, "created_utc")
    created.text = packet["created_utc"]

    audio_el = ET.SubElement(root, "audio")
    audio_el.set("sha256", packet["audio"]["sha256"])
    audio_el.set("bytes", str(packet["audio"]["bytes"]))

    measured_el = ET.SubElement(root, "measured_values")
    for key in sorted(measured):
        item = ET.SubElement(measured_el, "value")
        item.set("name", str(key))
        item.text = str(measured[key])

    unmeasured_el = ET.SubElement(root, "unmeasured_fields")
    for key in sorted(unmeasured):
        item = ET.SubElement(unmeasured_el, "field")
        item.set("name", str(key))
        item.text = "unmeasured"

    registration = ET.SubElement(root, "registration")
    registration.text = "not-filed"
    note = ET.SubElement(root, "note")
    note.text = (
        "Draft report. Values listed under measured_values were measured "
        "during the run that produced the audio. Fields listed under "
        "unmeasured_fields were not measured and are not asserted. "
        "No DARPA, TRL, or agency status is claimed."
    )
    return ET.tostring(root, encoding="unicode", xml_declaration=False)


def write_xml_report(xml_text: str, path: str) -> str:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        handle.write(xml_text)
        handle.write("\n")
    return path


UNMEASURED_FIELDS = [
    "darpa_sbir_phase",
    "project_code",
    "technology_readiness_level",
    "quantum_fidelity",
    "throughput_gbps",
    "uspto_registration_number",
    "wipo_registration_number",
    "live_bci_validation",
    "azure_quantum_annealing_result",
    "midi_2_0_support",
]
