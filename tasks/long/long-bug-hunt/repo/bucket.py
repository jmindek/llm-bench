def bucketize(x, edges):
    return sum(1 for e in edges if x >= e)
