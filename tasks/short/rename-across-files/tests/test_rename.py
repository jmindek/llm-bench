import invoice
import pricing
import report


def test_renamed_and_preserved():
    assert hasattr(pricing, "compute_sum")
    assert not hasattr(pricing, "get_sum")
    assert invoice.invoice_total([{"price": 1}]) == 1
    assert report.report_total([{"price": 2}]) == 4
