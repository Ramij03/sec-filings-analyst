import json

from filings.answer import Answer, Citation, answer_from_dict, answer_to_dict


def test_answer_round_trips_through_json():
    a = Answer("Revenue was $391.0 billion [F1].",
               [Citation("F1", "fact", "AAPL|revenue|2024", "https://www.sec.gov/x", None, "AAPL revenue FY2024")],
               False, ["h1"], 10, 5, 7, {"tickers": ["AAPL"]}, True, [{"id": "F1", "value": "1"}], ["m"], ["issue"])
    assert answer_from_dict(json.loads(json.dumps(answer_to_dict(a)))) == a
