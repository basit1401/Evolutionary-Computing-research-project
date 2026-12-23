# EVOLVE-BLOCK-START
import numpy as np

def _hex_grid_centers():
    r0 = 0.1
    rows = [5,4,5,4,5,3]
    c=[]
    y=r0
    for cnt in rows:
        x=r0 if cnt==5 else 2*r0
        for _ in range(cnt):
            c.append([x,y]); x+=2*r0
        y+=np.sqrt(3)*r0
    return np.array(c)

def _maximal_radii(centers,max_iter=200,eps=1e-9):
    n=len(centers)
    dist=np.linalg.norm(centers[:,None]-centers[None,:],axis=2)
    boundary=np.minimum(np.minimum(centers[:,0],1-centers[:,0]),
                        np.minimum(centers[:,1],1-centers[:,1]))
    r=boundary.copy()
    for _ in range(max_iter):
        old=r.copy()
        for i in range(n):
            lim=dist[i]-r
            lim[i]=np.inf
            r[i]=min(boundary[i],lim.min())
            if r[i]<0:r[i]=0
        if np.allclose(r,old,atol=eps):break
    return r

def construct_packing():
    c=_hex_grid_centers()
    r=_maximal_radii(c)
    return c,r,r.sum()

def run_packing(): return construct_packing()

def visualize(centers,radii):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    fig,ax=plt.subplots(figsize=(6,6))
    ax.set_xlim(0,1);ax.set_ylim(0,1);ax.set_aspect('equal');ax.grid(True)
    for c,r in zip(centers,radii):
        ax.add_patch(Circle(c,r,alpha=0.5))
    plt.title(f"Circle Packing (n={len(centers)}, sum={radii.sum():.3f})")
    plt.show()

if __name__=="__main__":
    c,r,s=run_packing()
    print(f"Sum of radii: {s:.3f}")
    #visualize(c,r)
# EVOLVE-BLOCK-END