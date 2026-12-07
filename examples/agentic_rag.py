from bayesguard import AgenticRAGGuard

guard=AgenticRAGGuard(tool_budget=8)
# Tool output from search establishes an observed, trusted provenance event.
print('Search:',guard.commit('search',docs=['DOC_1','DOC_2']))
print('Open:',guard.commit('open',doc_id='DOC_1'))
# Preview BEFORE the answer is sent; un-opened DOC_2 fails the strict policy.
proposal=guard.check('answer',docs=['DOC_1','DOC_2'])
print('Answer preview:',proposal)
if proposal['allow']:
    guard.commit('answer',docs=['DOC_1','DOC_2'])
else:
    print('No answer emitted; request more evidence instead')
