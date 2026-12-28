times = 300*np.ones_like(visible)
for n in range(len(visible)):
    for m in range(20):
        curr = n+0
        while visible[curr,m]==0:
            curr-=1
            if curr == -1:
                break
        if curr >-1:
            times[n,m] = n-curr
        curr = n+0
        while visible[curr,m]==0:
            curr += 1
            if curr == len(visible):
                break
        if curr != len(visible):
            times[n,m] = min(curr-n,times[n,m])