# The MCP Server and Version 2026-07-28 of the Protocol

The protocol changed a lot in July 2026: there are no sessions and no greeting any more, and each request stands alone. This page goes through the [official list of changes](https://modelcontextprotocol.io/specification/2026-07-28/changelog) one by one and says what our [server](../backend/mcp_server.py) does.

The [MCP SDK for Python](https://github.com/modelcontextprotocol/python-sdk) handles most of the changes. The [tests](../backend/tests/test_mcp_protocol.py) do not rely on that. They send plain HTTP requests, so they see what is really on the wire.

**Result:** of 28 changes, 15 are done, 13 are not needed, and none is missing.

| No. | Change | Status | Why, and which test shows it |
|---|---|---|---|
| M1 | No sessions, and no `Mcp-Session-Id` | Done | Each request carries its token, and the server keeps nothing between two requests: `test_the_first_request_can_already_call_a_tool` |
| M2 | No `initialize`. Version, client and abilities come with each request | Done | `test_what_was_removed_or_is_not_offered_does_not_exist`, `test_every_result_says_that_it_is_complete_and_who_sent_it` |
| M3 | New method `server/discover` | Done | `test_the_server_says_who_it_is_and_only_announces_what_it_does` |
| M4 | `subscriptions/listen` replaces the GET stream | Not needed | The tools never change while the server runs. So it offers no messages about changes, and does not announce them either: `test_the_server_says_who_it_is_and_only_announces_what_it_does` |
| M5 | `ping` and `logging/setLevel` are gone | Done | `test_what_was_removed_or_is_not_offered_does_not_exist` |
| M6 | Tasks are now an extension | Not needed | No tool runs so long that a client should come back later |
| M7 | The server asks by returning `input_required`, and the client sends the request again with the answer | Done | A yes erases exactly the document of the question: `test_a_yes_erases_exactly_the_document_of_the_question`. It is void for another user, and it works after a restart: `test_the_yes_of_somebody_else_does_not_count`, `test_another_process_or_a_restart_accepts_the_answer` |
| M8 | Every result has a `resultType` | Done | `test_every_result_says_that_it_is_complete_and_who_sent_it` |
| M9 | A broken stream cannot be continued | Done | `test_there_is_no_stream_to_open_with_get` |
| S1 | A field for extensions | Not needed | The server has none |
| S2 | The trace of the client travels in `_meta` | Done | The search shows up in the trace of the program that asked for it. `baggage` is ignored: `test_the_trace_of_the_client_goes_on_in_the_server`, `test_the_agent_the_server_and_the_search_are_one_trace` |
| S3 | The tools always come in the same order | Done | `test_the_tools_depend_on_the_rights_and_on_nothing_else` |
| S4 | `Mcp-Method` and `Mcp-Name` must match the body | Done | `test_the_headers_must_say_the_same_as_the_body` |
| S5 | Lists say how long and by whom they may be cached | Done | Always `private`, because the list of tools depends on the rights of the caller: `test_a_shared_cache_must_not_keep_a_list` |
| S6 | An unknown resource is error -32602 | Done | `test_errors_have_the_new_numbers` |
| S7 | Clients check who issued a login code (`iss`) | Not needed | The server has no login page. Its tokens come from a command |
| S8 | Clients name their type when they register | Not needed | Nobody registers here, for the same reason |
| S9 | Clients bind their credentials to the issuer | Not needed | The same reason |
| S10 | Schemas may use all of JSON Schema 2020-12 | Not needed | Allowed, but our arguments are simple |
| S11 | No message when a question on a web page is answered | Not needed | The server only asks with forms |
| S12 | New numbers for errors | Done | `test_errors_have_the_new_numbers` |
| D1 | Roots, Sampling and Logging are deprecated | Done | The server does not use them: `test_the_server_says_who_it_is_and_only_announces_what_it_does` |
| D2 | The old transport HTTP+SSE is deprecated | Done | It was never offered: `test_there_is_no_stream_to_open_with_get` |
| D3 | Two values of `includeContext` are deprecated | Not needed | They belong to Sampling |
| D4 | Dynamic registration of clients is deprecated | Not needed | There is none |
| O1 | The schema file allows decimal numbers | Not needed | Only for tools that read that file |
| O2 | Rules for how features are retired | Not needed | About the protocol, not about servers |
| O3 | Rules for how changes are proposed | Not needed | About the protocol, not about servers |

## What the check changed in our server

- **A pending question survives a restart.** The state of a question was sealed with a random key of the process. After a restart, or at a second process, the yes of the person was refused. The key now comes from the signing key that all processes share.
- **The server announced messages that it never sent.** It promised to tell clients about new tools and resources, but nothing here ever changes.
- **The version of the server was empty.**
- **Traces ended at the server.** Now the agent, the MCP server and the search are one trace.

## What to know

- Older clients still work. The server also speaks the versions before this one, and `test_phase3_mcp.py` runs the important tests with both.
- A yes can be sent a second time within 10 minutes by the same user, for the same document. The specification only demands more for actions that must never happen twice. Here a second erasure finds nothing, and a second addition changes nothing, except if the document was erased in between. A client that wants to cheat could also answer the question by itself. That gap is in the [README](../README.md#known-gaps).
- The official conformance tests were not run.
