# The agent's tools: called directly and over MCP

The same tools on the same machine, once as function calls and once through a real MCP server over HTTP. Both ways took turns. The agent used `granite4.1:3b`.

| | Same result | Direct, median | Over MCP, median |
|---|---:|---:|---:|
| Searches | 31 of 31 | 1.15 s | 1.18 s |
| Agent answers | 26 of 26 | 2.05 s | 2.07 s |

Over MCP, one search takes +17 ms (median of the differences). The agent made the same tool calls in 26 of 26 tasks, and its model read the same text from the tools in 26 of 26 tasks.

A model can change its words by itself, even at temperature 0. When the same task was asked twice without MCP, it gave the same answer in 26 of 26 tasks. The first run of each task is not counted, because the model server then still holds the prompt of another task.

Different searches: none. Different tool calls or texts: none. Different answers: none.
