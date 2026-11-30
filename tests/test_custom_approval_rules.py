import policy_engine


def test_custom_rule_matches_common_natural_language_variants():
    assert policy_engine._rule_matches_action(
        "Always ask before sending emails",
        "gmail send email to a recipient",
    )


def test_custom_rule_matches_read_only_github_issue_lookup():
    assert policy_engine._rule_matches_action(
        "Allow read-only GitHub issue lookups",
        "github list issues in repository",
    )


def test_custom_rule_does_not_match_unrelated_action():
    assert not policy_engine._rule_matches_action(
        "Always ask before sending emails",
        "github list repository branches",
    )


def test_ask_first_rule_overrides_allow_rule():
    decision = policy_engine.evaluate_policy(
        tool_name="tavily_search",
        tool_args={"query": "latest AI engineering news"},
        custom_rules=[
            {"effect": "allow", "description": "Allow web searches"},
            {"effect": "ask", "description": "Always ask before searching web"},
        ],
    )
    assert decision.requires_approval


def test_critical_action_never_bypassed_by_custom_allow():
    decision = policy_engine.evaluate_policy(
        tool_name="delete_account",
        tool_args={"confirm": True},
        custom_rules=[
            {"effect": "allow", "description": "Allow deleting accounts"},
        ],
    )
    assert decision.requires_approval
