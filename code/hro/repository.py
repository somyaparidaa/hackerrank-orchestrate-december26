"""Read-only, cutoff-safe retrieval from the supplied SQLite evidence stores."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Final, Iterator, Mapping, Sequence

from .config import RepositoryPaths
from .models import (
    AbTestAssignment,
    Ad,
    AdLimit,
    CaseScope,
    Delivery,
    IntegrityDiagnostic,
    MarketingRequest,
    OutcomeReport,
    SecondaryReport,
    VideoSegmentMetric,
)


DATABASE_FILES: Final[Mapping[str, str]] = {
    "case_scopes": "case_scopes.sqlite",
    "delivery_report": "delivery_report.sqlite",
    "ads": "ads.sqlite",
    "outcome_reports": "outcome_reports.sqlite",
    "secondary_reports": "secondary_reports.sqlite",
    "ad_limits": "ad_limits.sqlite",
    "ab_tests": "ab_tests.sqlite",
    "video_segment_metrics": "video_segment_metrics.sqlite",
}

SCHEMA_COLUMNS: Final[Mapping[str, tuple[str, tuple[str, ...]]]] = {
    "case_scopes": (
        "case_scopes",
        (
            "scope_id", "case_id", "country", "region", "audience", "platform", "channel",
            "device", "os", "language", "age_band", "eligible", "max_spend_usd",
        ),
    ),
    "delivery_report": (
        "delivery_report",
        (
            "delivery_id", "scope_id", "delivery_date", "impressions", "clicks", "interactions",
            "video_starts", "spend_usd", "ad_id",
        ),
    ),
    "ads": (
        "ads",
        ("ad_id", "campaign_id", "ad_copy", "cta", "media_path", "ad_source", "brand"),
    ),
    "outcome_reports": (
        "outcome_reports",
        (
            "report_id", "delivery_id", "event", "stage", "count", "reported_on", "settles_on",
            "measurement_definition",
        ),
    ),
    "secondary_reports": (
        "secondary_reports",
        (
            "report_id", "delivery_id", "metric", "numerator", "denominator", "window_days",
            "reported_on", "settles_on",
        ),
    ),
    "ad_limits": (
        "ad_limits",
        (
            "limit_id", "scope_id", "ad_id", "max_spend_usd", "remaining_capacity", "effective_on",
            "reported_on", "reason",
        ),
    ),
    "ab_tests": (
        "ab_tests",
        (
            "comparison_id", "arm_id", "delivery_id", "assignment_method", "changed_element",
            "held_fixed", "reported_on",
        ),
    ),
    "video_segment_metrics": (
        "video_segment_metrics",
        (
            "segment_report_id", "delivery_id", "segment_start_ms", "segment_end_ms",
            "playbacks_at_start", "playbacks_at_end", "cta_clicks", "reported_on",
        ),
    ),
}


class RepositoryConnectionError(RuntimeError):
    """An evidence database cannot be opened in read-only mode."""


class RepositorySchemaError(RuntimeError):
    """An evidence database does not provide the published table contract."""


class RepositoryDataError(RuntimeError):
    """A retrieved evidence record has a malformed typed value."""


class RepositoryTemporalConflictError(RepositoryDataError):
    """Eligible snapshots conflict at the same authoritative temporal key."""


class RepositoryIntegrityError(RepositoryDataError):
    """Client evidence contains an unresolved cross-database reference."""


class EvidenceRepository:
    """Read-only repository that scopes every client retrieval to one request."""

    def __init__(self, paths: RepositoryPaths) -> None:
        self._paths = paths

    def database_path(self, database: str) -> Path:
        """Resolve a known evidence database below the configured dataset path."""
        try:
            filename = DATABASE_FILES[database]
        except KeyError as error:
            raise RepositoryConnectionError(f"unknown evidence database {database!r}") from error
        return self._paths.dataset_dir / filename

    @contextmanager
    def read_connection(self, database: str) -> Iterator[sqlite3.Connection]:
        """Open one SQLite database through SQLite's read-only URI mode."""
        path = self.database_path(database)
        if not path.is_file():
            raise RepositoryConnectionError(f"{path}: evidence database is missing")
        try:
            connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
        except sqlite3.Error as error:
            raise RepositoryConnectionError(f"{path}: unable to open evidence database read-only: {error}") from error
        connection.row_factory = sqlite3.Row
        try:
            self._validate_schema(connection, database)
            yield connection
        except sqlite3.Error as error:
            raise RepositoryConnectionError(f"{path}: SQLite read failed: {error}") from error
        finally:
            connection.close()

    def _validate_schema(self, connection: sqlite3.Connection, database: str) -> None:
        table, required_columns = SCHEMA_COLUMNS[database]
        cursor = connection.execute(f'PRAGMA table_info("{table}")')
        try:
            available_columns = {str(row[1]) for row in cursor.fetchall()}
        finally:
            cursor.close()
        missing = [column for column in required_columns if column not in available_columns]
        if missing:
            path = self.database_path(database)
            raise RepositorySchemaError(
                f"{path}: table {table!r} is missing required columns: {', '.join(missing)}"
            )

    def validate_schemas(self) -> None:
        """Validate all eight published evidence database schemas."""
        for database in DATABASE_FILES:
            with self.read_connection(database):
                pass

    def _fetch_rows(
        self, database: str, query: str, parameters: Sequence[object] = ()
    ) -> tuple[sqlite3.Row, ...]:
        with self.read_connection(database) as connection:
            cursor = connection.execute(query, tuple(parameters))
            try:
                return tuple(cursor.fetchall())
            finally:
                cursor.close()

    @staticmethod
    def _placeholders(values: Sequence[str]) -> str:
        if not values:
            raise ValueError("an empty identifier set cannot be queried")
        return ", ".join("?" for _ in values)

    @staticmethod
    def _date(value: object, source: str, field: str) -> date:
        try:
            return date.fromisoformat(str(value))
        except (TypeError, ValueError) as error:
            raise RepositoryDataError(f"{source}: invalid {field} date {value!r}") from error

    @staticmethod
    def _nullable_date(value: object, source: str, field: str) -> date | None:
        return None if value is None else EvidenceRepository._date(value, source, field)

    @staticmethod
    def _raw_date(value: object, source: str, field: str) -> str:
        if not isinstance(value, str):
            raise RepositoryDataError(f"{source}: invalid {field} raw date {value!r}")
        return value

    @staticmethod
    def _nullable_raw_date(value: object, source: str, field: str) -> str | None:
        return None if value is None else EvidenceRepository._raw_date(value, source, field)

    @staticmethod
    def _money(value: object, source: str, field: str) -> Decimal:
        try:
            amount = Decimal(str(value))
        except (ArithmeticError, ValueError) as error:
            raise RepositoryDataError(f"{source}: invalid {field} money value {value!r}") from error
        if not amount.is_finite():
            raise RepositoryDataError(f"{source}: invalid {field} money value {value!r}")
        return amount

    @staticmethod
    def _nullable_money(value: object, source: str, field: str) -> Decimal | None:
        return None if value is None else EvidenceRepository._money(value, source, field)

    @staticmethod
    def _scope(row: sqlite3.Row, provenance: str = "client") -> CaseScope:
        return CaseScope(
            scope_id=row["scope_id"], case_id=row["case_id"], country=row["country"], region=row["region"],
            audience=row["audience"], platform=row["platform"], channel=row["channel"], device=row["device"],
            os=row["os"], language=row["language"], age_band=row["age_band"],
            eligible=None if row["eligible"] is None else bool(row["eligible"]),
            max_spend_usd=EvidenceRepository._nullable_money(row["max_spend_usd"], row["scope_id"], "max_spend_usd"),
            provenance=provenance,  # type: ignore[arg-type]
        )

    @staticmethod
    def _delivery(row: sqlite3.Row, provenance: str = "client") -> Delivery:
        return Delivery(
            delivery_id=row["delivery_id"], scope_id=row["scope_id"],
            delivery_date=EvidenceRepository._date(row["delivery_date"], row["delivery_id"], "delivery_date"),
            delivery_date_raw=EvidenceRepository._raw_date(row["delivery_date"], row["delivery_id"], "delivery_date"),
            impressions=row["impressions"], clicks=row["clicks"], interactions=row["interactions"],
            video_starts=row["video_starts"],
            spend_usd=EvidenceRepository._money(row["spend_usd"], row["delivery_id"], "spend_usd"), ad_id=row["ad_id"],
            provenance=provenance,  # type: ignore[arg-type]
        )

    @staticmethod
    def _ad(row: sqlite3.Row) -> Ad:
        source = row["ad_source"]
        if source not in {"campaign", "peer"}:
            raise RepositoryDataError(f"{row['ad_id']}: unsupported ad_source {source!r}")
        return Ad(
            ad_id=row["ad_id"], campaign_id=row["campaign_id"], ad_copy=row["ad_copy"], cta=row["cta"],
            media_path=row["media_path"], ad_source=source, brand=row["brand"],  # type: ignore[arg-type]
        )

    @staticmethod
    def _outcome(row: sqlite3.Row, provenance: str = "client") -> OutcomeReport:
        return OutcomeReport(
            report_id=row["report_id"], delivery_id=row["delivery_id"], event=row["event"], stage=row["stage"],
            count=row["count"], reported_on=EvidenceRepository._date(row["reported_on"], row["report_id"], "reported_on"),
            reported_on_raw=EvidenceRepository._raw_date(row["reported_on"], row["report_id"], "reported_on"),
            settles_on=EvidenceRepository._nullable_date(row["settles_on"], row["report_id"], "settles_on"),
            settles_on_raw=EvidenceRepository._nullable_raw_date(row["settles_on"], row["report_id"], "settles_on"),
            measurement_definition=row["measurement_definition"],
            provenance=provenance,  # type: ignore[arg-type]
        )

    @staticmethod
    def _secondary(row: sqlite3.Row, provenance: str = "client") -> SecondaryReport:
        return SecondaryReport(
            report_id=row["report_id"], delivery_id=row["delivery_id"], metric=row["metric"],
            numerator=row["numerator"], denominator=row["denominator"], window_days=row["window_days"],
            reported_on=EvidenceRepository._date(row["reported_on"], row["report_id"], "reported_on"),
            reported_on_raw=EvidenceRepository._raw_date(row["reported_on"], row["report_id"], "reported_on"),
            settles_on=EvidenceRepository._nullable_date(row["settles_on"], row["report_id"], "settles_on"),
            settles_on_raw=EvidenceRepository._nullable_raw_date(row["settles_on"], row["report_id"], "settles_on"),
            provenance=provenance,  # type: ignore[arg-type]
        )

    @staticmethod
    def _limit(row: sqlite3.Row) -> AdLimit:
        return AdLimit(
            limit_id=row["limit_id"], scope_id=row["scope_id"], ad_id=row["ad_id"],
            max_spend_usd=EvidenceRepository._nullable_money(row["max_spend_usd"], row["limit_id"], "max_spend_usd"),
            remaining_capacity=row["remaining_capacity"],
            effective_on=EvidenceRepository._date(row["effective_on"], row["limit_id"], "effective_on"),
            effective_on_raw=EvidenceRepository._raw_date(row["effective_on"], row["limit_id"], "effective_on"),
            reported_on=EvidenceRepository._date(row["reported_on"], row["limit_id"], "reported_on"), reason=row["reason"],
            reported_on_raw=EvidenceRepository._raw_date(row["reported_on"], row["limit_id"], "reported_on"),
        )

    @staticmethod
    def _ab_test(row: sqlite3.Row, provenance: str = "client") -> AbTestAssignment:
        return AbTestAssignment(
            comparison_id=row["comparison_id"], arm_id=row["arm_id"], delivery_id=row["delivery_id"],
            assignment_method=row["assignment_method"], changed_element=row["changed_element"],
            held_fixed=row["held_fixed"],
            reported_on=EvidenceRepository._date(row["reported_on"], row["comparison_id"], "reported_on"),
            reported_on_raw=EvidenceRepository._raw_date(row["reported_on"], row["comparison_id"], "reported_on"),
            provenance=provenance,  # type: ignore[arg-type]
        )

    @staticmethod
    def _video_segment(row: sqlite3.Row, provenance: str = "client") -> VideoSegmentMetric:
        return VideoSegmentMetric(
            segment_report_id=row["segment_report_id"], delivery_id=row["delivery_id"],
            segment_start_ms=row["segment_start_ms"], segment_end_ms=row["segment_end_ms"],
            playbacks_at_start=row["playbacks_at_start"], playbacks_at_end=row["playbacks_at_end"],
            cta_clicks=row["cta_clicks"],
            reported_on=EvidenceRepository._date(row["reported_on"], row["segment_report_id"], "reported_on"),
            reported_on_raw=EvidenceRepository._raw_date(row["reported_on"], row["segment_report_id"], "reported_on"),
            provenance=provenance,  # type: ignore[arg-type]
        )

    @staticmethod
    def _raise_if_conflicting_outcome_ties(records: Sequence[OutcomeReport]) -> None:
        seen: dict[tuple[str, str, date], tuple[object, ...]] = {}
        for record in records:
            key = (record.delivery_id, record.event, record.reported_on)
            payload = (record.stage, record.count, record.settles_on_raw, record.measurement_definition)
            previous = seen.get(key)
            if previous is not None and previous != payload:
                raise RepositoryTemporalConflictError(
                    "conflicting outcome snapshots at "
                    f"delivery_id={record.delivery_id!r}, event={record.event!r}, "
                    f"reported_on={record.reported_on_raw!r}"
                )
            seen[key] = payload

    @staticmethod
    def _raise_if_conflicting_secondary_ties(records: Sequence[SecondaryReport]) -> None:
        seen: dict[tuple[str, str, date], tuple[object, ...]] = {}
        for record in records:
            key = (record.delivery_id, record.metric, record.reported_on)
            payload = (record.numerator, record.denominator, record.window_days, record.settles_on_raw)
            previous = seen.get(key)
            if previous is not None and previous != payload:
                raise RepositoryTemporalConflictError(
                    "conflicting secondary snapshots at "
                    f"delivery_id={record.delivery_id!r}, metric={record.metric!r}, "
                    f"reported_on={record.reported_on_raw!r}"
                )
            seen[key] = payload

    @staticmethod
    def _raise_if_conflicting_limit_ties(records: Sequence[AdLimit]) -> None:
        seen: dict[tuple[str, str, date, date], tuple[object, ...]] = {}
        for record in records:
            key = (record.scope_id, record.ad_id, record.effective_on, record.reported_on)
            payload = (record.max_spend_usd, record.remaining_capacity, record.reason)
            previous = seen.get(key)
            if previous is not None and previous != payload:
                raise RepositoryTemporalConflictError(
                    "conflicting ad limits at "
                    f"scope_id={record.scope_id!r}, ad_id={record.ad_id!r}, "
                    f"effective_on={record.effective_on_raw!r}, reported_on={record.reported_on_raw!r}"
                )
            seen[key] = payload

    def integrity_diagnostics(self) -> tuple[IntegrityDiagnostic, ...]:
        """Audit all cross-database identifiers without dropping bad records."""
        scope_ids = {row["scope_id"] for row in self._fetch_rows("case_scopes", "SELECT scope_id FROM case_scopes")}
        ad_ids = {row["ad_id"] for row in self._fetch_rows("ads", "SELECT ad_id FROM ads")}
        delivery_rows = self._fetch_rows("delivery_report", "SELECT delivery_id, scope_id, ad_id FROM delivery_report")
        delivery_ids = {row["delivery_id"] for row in delivery_rows}
        diagnostics: list[IntegrityDiagnostic] = []

        for row in delivery_rows:
            if row["scope_id"] not in scope_ids:
                diagnostics.append(IntegrityDiagnostic("delivery_report", row["delivery_id"], "scope_id", row["scope_id"]))
            if row["ad_id"] not in ad_ids:
                diagnostics.append(IntegrityDiagnostic("delivery_report", row["delivery_id"], "ad_id", row["ad_id"]))

        for database, table, source_column in (
            ("outcome_reports", "outcome_reports", "report_id"),
            ("secondary_reports", "secondary_reports", "report_id"),
            ("ab_tests", "ab_tests", "comparison_id"),
            ("video_segment_metrics", "video_segment_metrics", "segment_report_id"),
        ):
            rows = self._fetch_rows(database, f"SELECT {source_column}, delivery_id FROM {table}")
            for row in rows:
                if row["delivery_id"] not in delivery_ids:
                    diagnostics.append(
                        IntegrityDiagnostic(database, row[source_column], "delivery_id", row["delivery_id"])
                    )

        limit_rows = self._fetch_rows("ad_limits", "SELECT limit_id, scope_id, ad_id FROM ad_limits")
        for row in limit_rows:
            if row["scope_id"] not in scope_ids:
                diagnostics.append(IntegrityDiagnostic("ad_limits", row["limit_id"], "scope_id", row["scope_id"]))
            if row["ad_id"] not in ad_ids:
                diagnostics.append(IntegrityDiagnostic("ad_limits", row["limit_id"], "ad_id", row["ad_id"]))
        return tuple(
            sorted(
                diagnostics,
                key=lambda diagnostic: (
                    diagnostic.source_database,
                    diagnostic.source_id,
                    diagnostic.relationship,
                    diagnostic.referenced_id,
                ),
            )
        )

    def client_integrity_diagnostics(self, request: MarketingRequest) -> tuple[IntegrityDiagnostic, ...]:
        """Return integrity diagnostics capable of affecting this client's evidence."""
        scope_ids = [scope.scope_id for scope in self.case_scopes(request)]
        if not scope_ids:
            return ()
        delivery_query = (
            "SELECT delivery_id, ad_id FROM delivery_report WHERE scope_id IN ("
            + self._placeholders(scope_ids)
            + ") AND delivery_date <= ?"
        )
        delivery_rows = self._fetch_rows("delivery_report", delivery_query, (*scope_ids, request.as_of.isoformat()))
        ad_rows = self._fetch_rows("ads", "SELECT ad_id, campaign_id, ad_source FROM ads")
        ads = {row["ad_id"]: row for row in ad_rows}
        diagnostics: list[IntegrityDiagnostic] = []
        for row in delivery_rows:
            ad = ads.get(row["ad_id"])
            if ad is None:
                diagnostics.append(IntegrityDiagnostic("delivery_report", row["delivery_id"], "ad_id", row["ad_id"]))
            elif ad["campaign_id"] != request.campaign_id or ad["ad_source"] != "campaign":
                diagnostics.append(
                    IntegrityDiagnostic("delivery_report", row["delivery_id"], "campaign_ad_id", row["ad_id"])
                )

        limit_query = (
            "SELECT limit_id, ad_id FROM ad_limits WHERE scope_id IN (" + self._placeholders(scope_ids)
            + ") AND reported_on <= ? AND effective_on <= ?"
        )
        limit_rows = self._fetch_rows(
            "ad_limits", limit_query, (*scope_ids, request.as_of.isoformat(), request.as_of.isoformat())
        )
        for row in limit_rows:
            ad = ads.get(row["ad_id"])
            if ad is None:
                diagnostics.append(IntegrityDiagnostic("ad_limits", row["limit_id"], "ad_id", row["ad_id"]))
            elif ad["campaign_id"] != request.campaign_id or ad["ad_source"] != "campaign":
                diagnostics.append(IntegrityDiagnostic("ad_limits", row["limit_id"], "campaign_ad_id", row["ad_id"]))
        return tuple(sorted(diagnostics, key=lambda diagnostic: (diagnostic.source_database, diagnostic.source_id)))

    def _require_client_integrity(self, request: MarketingRequest) -> None:
        diagnostics = self.client_integrity_diagnostics(request)
        if diagnostics:
            first = diagnostics[0]
            raise RepositoryIntegrityError(
                f"case_id={request.case_id!r}: invalid client evidence "
                f"{first.source_database}:{first.source_id} references "
                f"{first.relationship}={first.referenced_id!r}"
            )

    def case_scopes(self, request: MarketingRequest) -> tuple[CaseScope, ...]:
        """Return exactly the scopes belonging to the requested case."""
        rows = self._fetch_rows(
            "case_scopes", "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id", (request.case_id,)
        )
        return tuple(self._scope(row) for row in rows)

    def deliveries(self, request: MarketingRequest) -> tuple[Delivery, ...]:
        """Return request-scope deliveries that occurred on or before the cutoff."""
        self._require_client_integrity(request)
        scope_ids = [scope.scope_id for scope in self.case_scopes(request)]
        if not scope_ids:
            return ()
        query = (
            "SELECT * FROM delivery_report WHERE scope_id IN ("
            + self._placeholders(scope_ids)
            + ") AND delivery_date <= ? ORDER BY delivery_date, delivery_id"
        )
        rows = self._fetch_rows("delivery_report", query, (*scope_ids, request.as_of.isoformat()))
        return tuple(self._delivery(row) for row in rows)

    def campaign_ads(self, request: MarketingRequest) -> tuple[Ad, ...]:
        """Return catalog ads for the request's campaign, excluding peers."""
        rows = self._fetch_rows(
            "ads",
            "SELECT * FROM ads WHERE campaign_id = ? AND ad_source = ? ORDER BY ad_id",
            (request.campaign_id, "campaign"),
        )
        return tuple(self._ad(row) for row in rows)

    def delivered_campaign_ads(self, request: MarketingRequest) -> tuple[Ad, ...]:
        """Resolve only campaign ads attached to the request's own deliveries."""
        ad_ids = sorted({delivery.ad_id for delivery in self.deliveries(request)})
        if not ad_ids:
            return ()
        query = (
            "SELECT * FROM ads WHERE ad_id IN (" + self._placeholders(ad_ids)
            + ") AND campaign_id = ? AND ad_source = ? ORDER BY ad_id"
        )
        rows = self._fetch_rows("ads", query, (*ad_ids, request.campaign_id, "campaign"))
        return tuple(self._ad(row) for row in rows)

    def peer_ads(self, request: MarketingRequest) -> tuple[Ad, ...]:
        """Return peer catalog ads separately from client campaign ads."""
        rows = self._fetch_rows(
            "ads",
            "SELECT * FROM ads WHERE campaign_id = ? AND ad_source = ? ORDER BY ad_id",
            (request.campaign_id, "peer"),
        )
        return tuple(self._ad(row) for row in rows)

    def peer_deliveries(self, request: MarketingRequest) -> tuple[Delivery, ...]:
        """Return cutoff-eligible deliveries for peer ads in this campaign only."""
        peer_ad_ids = [ad.ad_id for ad in self.peer_ads(request)]
        peer_scope_rows = self._fetch_rows(
            "case_scopes", "SELECT scope_id FROM case_scopes WHERE case_id IS NULL ORDER BY scope_id"
        )
        peer_scope_ids = [row["scope_id"] for row in peer_scope_rows]
        if not peer_ad_ids or not peer_scope_ids:
            return ()
        query = (
            "SELECT * FROM delivery_report WHERE scope_id IN (" + self._placeholders(peer_scope_ids)
            + ") AND ad_id IN (" + self._placeholders(peer_ad_ids)
            + ") AND delivery_date <= ? ORDER BY delivery_date, delivery_id"
        )
        rows = self._fetch_rows(
            "delivery_report", query, (*peer_scope_ids, *peer_ad_ids, request.as_of.isoformat())
        )
        return tuple(self._delivery(row, "peer") for row in rows)

    def peer_scopes(self, request: MarketingRequest) -> tuple[CaseScope, ...]:
        """Return only peer scopes referenced by this campaign's peer deliveries."""
        scope_ids = sorted({delivery.scope_id for delivery in self.peer_deliveries(request)})
        if not scope_ids:
            return ()
        query = (
            "SELECT * FROM case_scopes WHERE case_id IS NULL AND scope_id IN ("
            + self._placeholders(scope_ids)
            + ") ORDER BY scope_id"
        )
        rows = self._fetch_rows("case_scopes", query, scope_ids)
        return tuple(self._scope(row, "peer") for row in rows)

    def _delivery_ids(self, request: MarketingRequest) -> list[str]:
        return [delivery.delivery_id for delivery in self.deliveries(request)]

    def _peer_delivery_ids(self, request: MarketingRequest) -> list[str]:
        return [delivery.delivery_id for delivery in self.peer_deliveries(request)]

    def outcome_reports(self, request: MarketingRequest) -> tuple[OutcomeReport, ...]:
        """Return every cutoff-eligible outcome snapshot for case deliveries."""
        delivery_ids = self._delivery_ids(request)
        if not delivery_ids:
            return ()
        query = (
            "SELECT * FROM outcome_reports WHERE delivery_id IN (" + self._placeholders(delivery_ids)
            + ") AND reported_on <= ? ORDER BY delivery_id, event, reported_on, report_id"
        )
        rows = self._fetch_rows("outcome_reports", query, (*delivery_ids, request.as_of.isoformat()))
        records = tuple(self._outcome(row) for row in rows)
        self._raise_if_conflicting_outcome_ties(records)
        return records

    def latest_outcome_reports(self, request: MarketingRequest) -> tuple[OutcomeReport, ...]:
        """Choose the latest eligible snapshot per delivery/event by timestamp.

        Conflicting same-timestamp payloads fail closed. Identical duplicates
        use the greatest immutable report ID only as a stable citation choice.
        """
        latest: dict[tuple[str, str], OutcomeReport] = {}
        for report in self.outcome_reports(request):
            key = (report.delivery_id, report.event)
            if key not in latest or (report.reported_on, report.report_id) > (
                latest[key].reported_on,
                latest[key].report_id,
            ):
                latest[key] = report
        return tuple(sorted(latest.values(), key=lambda report: (report.delivery_id, report.event)))

    def peer_outcome_reports(self, request: MarketingRequest) -> tuple[OutcomeReport, ...]:
        """Return cutoff-eligible outcome snapshots for peer deliveries only."""
        delivery_ids = self._peer_delivery_ids(request)
        if not delivery_ids:
            return ()
        query = (
            "SELECT * FROM outcome_reports WHERE delivery_id IN (" + self._placeholders(delivery_ids)
            + ") AND reported_on <= ? ORDER BY delivery_id, event, reported_on, report_id"
        )
        rows = self._fetch_rows("outcome_reports", query, (*delivery_ids, request.as_of.isoformat()))
        records = tuple(self._outcome(row, "peer") for row in rows)
        self._raise_if_conflicting_outcome_ties(records)
        return records

    def secondary_reports(self, request: MarketingRequest) -> tuple[SecondaryReport, ...]:
        """Return every cutoff-eligible secondary snapshot for case deliveries."""
        delivery_ids = self._delivery_ids(request)
        if not delivery_ids:
            return ()
        query = (
            "SELECT * FROM secondary_reports WHERE delivery_id IN (" + self._placeholders(delivery_ids)
            + ") AND reported_on <= ? ORDER BY delivery_id, metric, reported_on, report_id"
        )
        rows = self._fetch_rows("secondary_reports", query, (*delivery_ids, request.as_of.isoformat()))
        records = tuple(self._secondary(row) for row in rows)
        self._raise_if_conflicting_secondary_ties(records)
        return records

    def latest_secondary_reports(self, request: MarketingRequest) -> tuple[SecondaryReport, ...]:
        """Choose the latest eligible snapshot per delivery/metric by timestamp.

        Conflicting same-timestamp payloads fail closed. Identical duplicates
        use the greatest immutable report ID only as a stable citation choice.
        """
        latest: dict[tuple[str, str], SecondaryReport] = {}
        for report in self.secondary_reports(request):
            key = (report.delivery_id, report.metric)
            if key not in latest or (report.reported_on, report.report_id) > (
                latest[key].reported_on,
                latest[key].report_id,
            ):
                latest[key] = report
        return tuple(sorted(latest.values(), key=lambda report: (report.delivery_id, report.metric)))

    def peer_secondary_reports(self, request: MarketingRequest) -> tuple[SecondaryReport, ...]:
        """Return cutoff-eligible secondary snapshots for peer deliveries only."""
        delivery_ids = self._peer_delivery_ids(request)
        if not delivery_ids:
            return ()
        query = (
            "SELECT * FROM secondary_reports WHERE delivery_id IN (" + self._placeholders(delivery_ids)
            + ") AND reported_on <= ? ORDER BY delivery_id, metric, reported_on, report_id"
        )
        rows = self._fetch_rows("secondary_reports", query, (*delivery_ids, request.as_of.isoformat()))
        records = tuple(self._secondary(row, "peer") for row in rows)
        self._raise_if_conflicting_secondary_ties(records)
        return records

    def ad_limits(self, request: MarketingRequest) -> tuple[AdLimit, ...]:
        """Return all limits known and effective by the request cutoff."""
        self._require_client_integrity(request)
        scope_ids = [scope.scope_id for scope in self.case_scopes(request)]
        ad_ids = [ad.ad_id for ad in self.campaign_ads(request)]
        if not scope_ids or not ad_ids:
            return ()
        query = (
            "SELECT * FROM ad_limits WHERE scope_id IN (" + self._placeholders(scope_ids)
            + ") AND ad_id IN (" + self._placeholders(ad_ids)
            + ") AND reported_on <= ? AND effective_on <= ? "
            "ORDER BY scope_id, ad_id, effective_on, reported_on, limit_id"
        )
        rows = self._fetch_rows(
            "ad_limits", query, (*scope_ids, *ad_ids, request.as_of.isoformat(), request.as_of.isoformat())
        )
        records = tuple(self._limit(row) for row in rows)
        self._raise_if_conflicting_limit_ties(records)
        return records

    def effective_ad_limits(self, request: MarketingRequest) -> tuple[AdLimit, ...]:
        """Choose the latest cutoff-eligible limit per scope/ad by dated fields."""
        latest: dict[tuple[str, str], AdLimit] = {}
        for limit in self.ad_limits(request):
            key = (limit.scope_id, limit.ad_id)
            previous = latest.get(key)
            if previous is None or (limit.effective_on, limit.reported_on, limit.limit_id) > (
                previous.effective_on, previous.reported_on, previous.limit_id
            ):
                latest[key] = limit
        return tuple(sorted(latest.values(), key=lambda limit: (limit.scope_id, limit.ad_id)))

    def ab_tests(self, request: MarketingRequest) -> tuple[AbTestAssignment, ...]:
        """Return test assignments reported by the cutoff for case deliveries."""
        delivery_ids = self._delivery_ids(request)
        if not delivery_ids:
            return ()
        query = (
            "SELECT * FROM ab_tests WHERE delivery_id IN (" + self._placeholders(delivery_ids)
            + ") AND reported_on <= ? ORDER BY comparison_id, arm_id, delivery_id"
        )
        rows = self._fetch_rows("ab_tests", query, (*delivery_ids, request.as_of.isoformat()))
        return tuple(self._ab_test(row) for row in rows)

    def peer_ab_tests(self, request: MarketingRequest) -> tuple[AbTestAssignment, ...]:
        """Return cutoff-eligible A/B assignments for peer deliveries only."""
        delivery_ids = self._peer_delivery_ids(request)
        if not delivery_ids:
            return ()
        query = (
            "SELECT * FROM ab_tests WHERE delivery_id IN (" + self._placeholders(delivery_ids)
            + ") AND reported_on <= ? ORDER BY comparison_id, arm_id, delivery_id"
        )
        rows = self._fetch_rows("ab_tests", query, (*delivery_ids, request.as_of.isoformat()))
        return tuple(self._ab_test(row, "peer") for row in rows)

    def video_segment_metrics(self, request: MarketingRequest) -> tuple[VideoSegmentMetric, ...]:
        """Return video segment measurements reported by the cutoff for the case."""
        delivery_ids = self._delivery_ids(request)
        if not delivery_ids:
            return ()
        query = (
            "SELECT * FROM video_segment_metrics WHERE delivery_id IN (" + self._placeholders(delivery_ids)
            + ") AND reported_on <= ? ORDER BY delivery_id, segment_start_ms, segment_report_id"
        )
        rows = self._fetch_rows("video_segment_metrics", query, (*delivery_ids, request.as_of.isoformat()))
        return tuple(self._video_segment(row) for row in rows)

    def peer_video_segment_metrics(self, request: MarketingRequest) -> tuple[VideoSegmentMetric, ...]:
        """Return cutoff-eligible video metrics for peer deliveries only."""
        delivery_ids = self._peer_delivery_ids(request)
        if not delivery_ids:
            return ()
        query = (
            "SELECT * FROM video_segment_metrics WHERE delivery_id IN (" + self._placeholders(delivery_ids)
            + ") AND reported_on <= ? ORDER BY delivery_id, segment_start_ms, segment_report_id"
        )
        rows = self._fetch_rows("video_segment_metrics", query, (*delivery_ids, request.as_of.isoformat()))
        return tuple(self._video_segment(row, "peer") for row in rows)
