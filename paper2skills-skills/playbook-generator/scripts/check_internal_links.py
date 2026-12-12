#!/usr/bin/env python3
"""Crawl generated HTML and fail when a static internal target is missing."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit


# The site ships no server-rendered routes, so nothing may be excused from the
# static link gate by default; pass --allow-runtime-route for a deliberate case.
DEFAULT_RUNTIME_ROUTES: tuple[str, ...] = ()
REFERENCE_ATTRIBUTES = {
    "a": ("href",),
    "form": ("action",),
    "link": ("href",),
    "script": ("src",),
}

# Social-card images are the one meta-carried asset reference the builder emits
# unconditionally; a typo there is a broken share preview nobody notices.
META_ASSET_FIELDS = {"og:image", "twitter:image"}


class _ReferenceParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.references: list[tuple[str, str]] = []
        # The site's own origin, self-declared by the canonical URL every page
        # emits, so same-origin absolute asset URLs need no external config.
        self.declared_origin: str = ""

    def _collect(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {key.lower(): value for key, value in attrs}
        if tag.lower() == "meta":
            key = (attr_map.get("property") or attr_map.get("name") or "").lower()
            value = attr_map.get("content")
            if key in META_ASSET_FIELDS and value:
                self.references.append((f"meta.{key}", value))
            if key == "og:url" and value:
                self.declared_origin = (urlsplit(value).netloc or "").lower()
            return
        wanted = REFERENCE_ATTRIBUTES.get(tag.lower())
        if not wanted:
            return
        for attribute in wanted:
            value = attr_map.get(attribute)
            if value is not None:
                self.references.append((f"{tag.lower()}.{attribute}", value))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._collect(tag, attrs)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._collect(tag, attrs)


def _is_runtime_route(path: str, routes: tuple[str, ...]) -> bool:
    normalized = "/" + path.lstrip("/")
    for route in routes:
        normalized_route = "/" + route.strip("/")
        if normalized == normalized_route or normalized.startswith(normalized_route + "/"):
            return True
    return False


def _resolved_label(root: Path, target: Path) -> str:
    try:
        return target.relative_to(root).as_posix()
    except ValueError:
        return target.as_posix()


def check_internal_links(
    output_root: Path,
    *,
    runtime_routes: tuple[str, ...] = DEFAULT_RUNTIME_ROUTES,
) -> dict[str, Any]:
    """Return a deterministic integrity report for generated HTML references."""

    root = output_root.resolve()
    html_files = sorted(root.rglob("*.html"))
    references_by_kind: Counter[str] = Counter()
    skipped: Counter[str] = Counter()
    same_origin_checked = 0
    missing: list[dict[str, str]] = []

    for page in html_files:
        parser = _ReferenceParser()
        parser.feed(page.read_text(encoding="utf-8"))
        page_label = page.relative_to(root).as_posix()

        for kind, raw_reference in parser.references:
            references_by_kind[kind] += 1
            reference = raw_reference.strip()
            parsed = urlsplit(reference)

            same_origin = bool(parser.declared_origin) and parsed.netloc.lower() == parser.declared_origin
            if (parsed.scheme or parsed.netloc or reference.startswith("//")) and not same_origin:
                skipped["external"] += 1
                continue
            if same_origin:
                same_origin_checked += 1

            path = unquote(parsed.path)
            if not path:
                skipped["non_file"] += 1
                continue
            if _is_runtime_route(path, runtime_routes):
                skipped["runtime_route"] += 1
                continue

            if path.startswith("/"):
                target = root / path.lstrip("/")
            else:
                target = page.parent / path
            target = target.resolve()
            if path.endswith("/") or target.is_dir():
                target = target / "index.html"

            if not target.is_file():
                missing.append(
                    {
                        "page": page_label,
                        "ref": reference,
                        "kind": kind,
                        "resolved": _resolved_label(root, target),
                    }
                )

    grouped: Counter[tuple[str, str, str]] = Counter(
        (item["ref"], item["kind"], item["resolved"]) for item in missing
    )
    missing_unique = [
        {"count": count, "ref": ref, "kind": kind, "resolved": resolved}
        for (ref, kind, resolved), count in sorted(
            grouped.items(), key=lambda item: (-item[1], item[0][2], item[0][0])
        )
    ]

    return {
        "output_root": root.as_posix(),
        "html_files": len(html_files),
        "references_checked": sum(references_by_kind.values()),
        "references_by_kind": dict(sorted(references_by_kind.items())),
        "same_origin_absolute_checked": same_origin_checked,
        "runtime_routes": list(runtime_routes),
        "skipped": dict(sorted(skipped.items())),
        "missing_count": len(missing),
        "missing_unique_count": len(missing_unique),
        "missing_unique": missing_unique,
        "missing": missing,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Generated Playbook output directory")
    parser.add_argument("--json-out", type=Path, help="Optional report path")
    parser.add_argument(
        "--allow-runtime-route",
        action="append",
        default=[],
        help="Additional server-side route to exclude from static file checks",
    )
    args = parser.parse_args()

    if not args.root.is_dir():
        parser.error(f"output directory does not exist: {args.root}")

    runtime_routes = tuple(
        dict.fromkeys(DEFAULT_RUNTIME_ROUTES + tuple(args.allow_runtime_route))
    )
    report = check_internal_links(args.root, runtime_routes=runtime_routes)
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 1 if report["missing_count"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
