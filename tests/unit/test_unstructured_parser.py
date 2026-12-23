from pathlib import Path
from types import SimpleNamespace

from app.config.settings import Settings
from app.core.enums import DocumentCategory
from app.retrieval.chunking import chunk_markdown, stable_chunk_id
from app.retrieval.unstructured_parser import (
    ParsedElement,
    elements_to_chunks,
    list_knowledge_files,
    parse_path,
)

FIXTURE_HTML = Path("tests/fixtures/docs/policy.html")


class _FakeElement:
    def __init__(
        self,
        category: str,
        text: str,
        *,
        page_number: int | None = None,
        table_html: str | None = None,
    ) -> None:
        self.category = category
        self.text = text
        self.metadata = SimpleNamespace(page_number=page_number, text_as_html=table_html)


def _settings(**overrides) -> Settings:
    data = {
        "app_env": "testing",
        "unstructured_enabled": True,
        "unstructured_force": False,
    }
    data.update(overrides)
    return Settings(**data)


def test_title_becomes_section_and_table_stays_whole() -> None:
    elements = [
        _FakeElement("Header", "学校页眉"),
        _FakeElement("Title", "选课规则", page_number=1),
        _FakeElement("NarrativeText", "退课超过两周不再受理。", page_number=1),
        _FakeElement(
            "Table",
            "场景 审核部门\n退课申请 教务处审核",
            page_number=2,
            table_html="<table><tr><td>审核部门</td></tr></table>",
        ),
        _FakeElement("Footer", "页脚"),
        _FakeElement("PageBreak", ""),
    ]
    chunks = elements_to_chunks(
        elements,
        document_id="course_drop_policy",
        title="course_drop_policy",
        category=DocumentCategory.ACADEMIC,
        source="policy.pdf",
    )
    assert [c.section for c in chunks] == ["选课规则", "选课规则"]
    assert chunks[0].metadata["element_type"] == "NarrativeText"
    assert chunks[1].metadata["element_type"] == "Table"
    assert chunks[1].metadata["table_html"].startswith("<table>")
    assert chunks[1].metadata["page_number"] == "2"
    assert chunks[1].metadata["parser"] == "unstructured"
    assert "教务处审核" in chunks[1].content


def test_table_is_not_windowed() -> None:
    body = "选课规则行。" * 100
    assert len(body) > 500
    chunks = elements_to_chunks(
        [_FakeElement("Table", body, table_html="<table><tr><td>x</td></tr></table>")],
        document_id="exam_rules",
        title="exam_rules",
        category=DocumentCategory.GENERAL,
        source="t.pdf",
    )
    assert len(chunks) == 1
    assert chunks[0].metadata["element_type"] == "Table"
    assert chunks[0].content == body
    elements = [
        ParsedElement(category="Image", text=""),
        ParsedElement(category="Image", text="  宿舍设施损坏照片说明  ", page_number="3"),
        ParsedElement(category="ListItem", text="报修时请拍照。"),
    ]
    chunks = elements_to_chunks(
        elements,
        document_id="exam_rules",
        title="exam_rules",
        category=DocumentCategory.GENERAL,
        source="photo.png",
    )
    assert len(chunks) == 2
    assert chunks[0].metadata["element_type"] == "Image"
    assert "宿舍设施损坏" in chunks[0].content
    assert chunks[1].metadata["element_type"] == "ListItem"


def test_unstructured_chunk_ids_are_stable() -> None:
    elements = [
        _FakeElement("Title", "A"),
        _FakeElement("NarrativeText", "hello world"),
        _FakeElement("Title", "B"),
        _FakeElement("NarrativeText", "second section about course selection"),
    ]
    once = elements_to_chunks(
        elements,
        document_id="course_drop_policy",
        title="t",
        category=DocumentCategory.ACADEMIC,
        source="x",
    )
    twice = elements_to_chunks(
        elements,
        document_id="course_drop_policy",
        title="t",
        category=DocumentCategory.ACADEMIC,
        source="x",
    )
    assert [c.chunk_id for c in once] == [c.chunk_id for c in twice]
    assert once[0].chunk_id == stable_chunk_id("course_drop_policy", 0)


def test_parse_path_uses_injected_partition(tmp_path: Path) -> None:
    path = tmp_path / "course_drop_policy.pdf"
    path.write_bytes(b"%PDF-fake")

    def fake_partition(_path: Path) -> list[_FakeElement]:
        return [
            _FakeElement("Title", "选课"),
            _FakeElement("NarrativeText", "退课超过两周不再受理。"),
        ]

    chunks = parse_path(
        path,
        document_id="doc",
        title="course_drop_policy",
        category=DocumentCategory.ACADEMIC,
        settings=_settings(),
        partition_fn=fake_partition,
    )
    assert len(chunks) == 1
    assert chunks[0].section == "选课"
    assert chunks[0].metadata["parser"] == "unstructured"


def test_parse_path_skips_non_markdown_without_unstructured(tmp_path: Path) -> None:
    path = tmp_path / "scan.png"
    path.write_bytes(b"\x89PNG")
    chunks = parse_path(
        path,
        document_id="scan",
        title="scan",
        category=DocumentCategory.FAQ,
        settings=_settings(),
    )
    assert chunks == []


def test_parse_path_falls_back_to_markdown(tmp_path: Path) -> None:
    path = tmp_path / "course_selection.md"
    path.write_text("## 选课\n\n退课超过两周不再受理。\n", encoding="utf-8")
    chunks = parse_path(
        path,
        document_id="doc",
        title="course_drop_policy",
        category=DocumentCategory.ACADEMIC,
        settings=_settings(),
    )
    assert chunks
    assert chunks[0].section == "选课"
    assert chunks[0].metadata["parser"] == "markdown"


def test_parse_path_partition_error_falls_back_markdown(tmp_path: Path) -> None:
    path = tmp_path / "faq.md"
    path.write_text("# FAQ\n\n选课系统开学前一周开放。\n", encoding="utf-8")

    def boom(_path: Path) -> list[_FakeElement]:
        raise RuntimeError("ocr crashed")

    chunks = parse_path(
        path,
        document_id="faq",
        title="faq",
        category=DocumentCategory.FAQ,
        settings=_settings(),
        partition_fn=boom,
    )
    assert chunks
    assert chunks[0].metadata["parser"] == "markdown"


def test_html_fixture_with_injected_partition() -> None:
    assert FIXTURE_HTML.is_file()

    def fake_partition(_path: Path) -> list[_FakeElement]:
        return [
            _FakeElement("Title", "选课规则"),
            _FakeElement("NarrativeText", "退课超过两周不再受理。"),
            _FakeElement(
                "Table",
                "场景 审核部门 退课申请 教务处审核",
                table_html="<table><tr><td>教务处审核</td></tr></table>",
            ),
        ]

    chunks = parse_path(
        FIXTURE_HTML,
        document_id="policy",
        title="policy",
        category=DocumentCategory.ACADEMIC,
        settings=_settings(),
        partition_fn=fake_partition,
    )
    assert len(chunks) == 2
    assert chunks[1].metadata["element_type"] == "Table"


def test_list_knowledge_files_includes_supported_suffixes(tmp_path: Path) -> None:
    (tmp_path / "course_selection.md").write_text("# a\n", encoding="utf-8")
    (tmp_path / "exam_rules.pdf").write_bytes(b"%PDF")
    (tmp_path / "ignore.txt").write_text("nope", encoding="utf-8")
    (tmp_path / ".hidden.md").write_text("# hidden\n", encoding="utf-8")
    files = list_knowledge_files(tmp_path)
    names = {path.name for path in files}
    assert names == {"course_selection.md", "exam_rules.pdf"}


def test_markdown_fallback_chunk_ids_still_stable() -> None:
    text = "## A\n\nhello world\n\n## B\n\nsecond section about course selection"
    once = chunk_markdown(
        text,
        document_id="course_drop_policy",
        title="t",
        category=DocumentCategory.ACADEMIC,
        source="x",
    )
    twice = chunk_markdown(
        text,
        document_id="course_drop_policy",
        title="t",
        category=DocumentCategory.ACADEMIC,
        source="x",
    )
    assert [c.chunk_id for c in once] == [c.chunk_id for c in twice]
