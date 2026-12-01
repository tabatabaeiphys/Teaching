import networkx as nx
import numpy as np
import heapq
from networkx.linalg import laplacian_matrix
from scipy.sparse import csr_matrix
import pandas as pd
from numpy.linalg import eigvals
from scipy.linalg import expm          # dense-matrix exponential
from collections import defaultdict, deque   # ← here
import heapq


#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++





def DC(G):
    """
    Computes the Degree Centrality for all nodes in the graph G using NetworkX's built-in function.
    
    Parameters:
        G (networkx.Graph): An undirected or directed graph.
    
    Returns:
        np.array: A numpy array where each element corresponds to the degree centrality of a node.
    """
    nodes = list(G)
    dc_dict = nx.degree_centrality(G)  # Use built-in function
   # dc_vector = np.array(list(dc_dict.values()))  # Convert to numpy array
    
    return np.array([dc_dict[i] for i in nodes],float)


def  BC(G):
    """
    Compute Betweenness Centrality for all nodes in the graph.

    Parameters:
    G (networkx.Graph): An undirected, connected networkx graph.

    Returns:
    np.array: A vector where the i-th element is the betweenness centrality of node i.
    """
    nodes = list(G)
    betweenness_dict = nx.betweenness_centrality(G, normalized=True)  # Compute centrality
    #betweenness_vector = np.array([betweenness_dict[node] for node in sorted(G.nodes())])  # Convert to NumPy array
    
    return np.array([betweenness_dict[j] for j in nodes],float)


def random_walk_betweenness(G): # G is connected so we shoudent wory about connectivity of graph 
    
    """
    Compute Random Walk Betweenness Centrality for all nodes in the graph.

    Parameters:
    G (networkx.Graph): An undirected, connected networkx graph.

    Returns:
    np.array: A vector where the i-th element is the random walk betweenness centrality of node i.
    """
    rw_betweenness_dict = nx.current_flow_betweenness_centrality(G, normalized=True)  # Compute centrality
    rw_betweenness_vector = np.array([rw_betweenness_dict[node] for node in sorted(G.nodes())])  # Convert to NumPy array
    
    return rw_betweenness_vector


# def bridge_centrality(G):
#     """
#     Computes the bridge centrality for all nodes in the graph G.

#     BRC(i) = betweenness(i) × (1/d_i) / sum_j∈N(i) (1/d_j)

#     Parameters:
#         G (networkx.Graph): An undirected graph.

#     Returns:
#         np.ndarray: Bridge centrality values for each node in order of G.nodes().
#     """
#     betweenness = nx.betweenness_centrality(G)
#     brc = []

#     for i in G.nodes():
#         d_i = G.degree(i)
#         if d_i == 0:
#             brc.append(0.0)
#             continue
#         sum_inv_deg = sum(1 / max(G.degree(j), 1e-8) for j in G.neighbors(i))
        
#         #sum_inv_deg = sum(1 / G.degree(j) for j in G.neighbors(i) if G.degree(j) > 0)
#         local_bridge_coeff = (1 / d_i) / sum_inv_deg if sum_inv_deg > 0 else 0.0
#         brc_i = betweenness[i] * local_bridge_coeff
#         brc.append(brc_i)



#     return np.array(brc)

#####################################################################################
def bridge_centrality(G):
    """
    Bridge centrality (Hwang et al., 2008).

      BRC(i) = betweenness(i) × BC_i,
      BC_i   = (1/d_i) ÷ Σ_{j∈N(i)∪{i}} (1/d_j)
    """
    nodes = list(G.nodes())           # preserve external node order
    deg   = dict(G.degree())          # {node: degree}
    btw   = nx.betweenness_centrality(G, normalized=True)

    brc = np.zeros(len(nodes))
    for idx, v in enumerate(nodes):
        d_i = deg[v]
        if d_i == 0:
            continue                  # isolated
        # -------- add focal node i to the denominator -------------
        sum_inv = (1 / d_i) + sum(1 / deg[nbr] for nbr in G.neighbors(v))
        brc[idx] = btw[v] * (1 / d_i) / sum_inv
    return brc

#### we modified bridg centrality here !               
##########################################################################################
############ its with normalization test 
##########################################################################################



def bridge_centrality(G):
    """
    Computes the bridge centrality for all nodes in the graph G.
    
    Parameters:
        G (networkx.Graph): An undirected graph.
    
    Returns:
        dict: A dictionary where keys are nodes and values are their bridge centrality.
    """
    # Compute betweenness centrality
    betweenness = nx.betweenness_centrality(G)
    
    # Compute Bc_i for each node
    bc_values = {}
    for i in G.nodes():
        d_i = G.degree(i)
        if d_i == 0:
            bc_values[i] = 0  # If isolated node, set Bc to 0
            continue
        
        sum_inv_deg = sum(1 / G.degree(j) for j in G.neighbors(i))
        bc_values[i] = (1 / d_i) / sum_inv_deg if sum_inv_deg > 0 else 0
    
    # Compute BRC_i
    bridge_centrality_values = np.array([betweenness[i] * bc_values[i] for i in G.nodes()])
    return bridge_centrality_values








# def bridge_centrality(G):
#     """
#     Computes the bridge centrality for all nodes in the graph G.
    
#     Parameters:
#         G (networkx.Graph): An undirected graph.
    
#     Returns:
#         dict: A dictionary where keys are nodes and values are their bridge centrality.
#     """
#     # Compute betweenness centrality
#     betweenness = nx.betweenness_centrality(G)
    
#     # Compute Bc_i for each node
#     bc_values = {}
#     for i in G.nodes():
#         d_i = G.degree(i)
#         if d_i == 0:
#             bc_values[i] = 0  # If isolated node, set Bc to 0
#             continue
        
#         sum_inv_deg = sum(1 / G.degree(j) for j in G.neighbors(i))
#         bc_values[i] = (1 / d_i) / sum_inv_deg if sum_inv_deg > 0 else 0
    
#     # Compute BRC_i
#     bridge_centrality_values = np.array([betweenness[i] * bc_values[i] for i in G.nodes()])

#     return bridge_centrality_values

def CC(G): # closeness centrality 
    """
    Computes the closeness centrality for all nodes in graph G.
    Uses Dijkstra’s algorithm for weighted graphs and BFS for unweighted graphs.
    
    :param G: NetworkX graph (weighted or unweighted)
    :return: A NumPy array containing the closeness centrality of each node
    """
    nodes=list(G.nodes())
    cc_dict = nx.closeness_centrality(G, distance="weight")  # Fast built-in method
    #cc_vector = np.array([cc_dict[node] for node in G.nodes()])  # Convert to NumPy array
    return np.array([cc_dict[k] for k in nodes])


def closeness_centrality_mfpt(G):
    """
    Random-Walk (MFPT) Closeness Centrality
    Rochat & Falk (2010), Newman (2010) ch. 10.4

    Works for an undirected *connected* NetworkX graph.
    Returns a NumPy vector in node order list(G.nodes()).
    """
    A = nx.to_numpy_array(G, dtype=float)
    N = A.shape[0]

    # Transition matrix P = D⁻¹ A
    deg = A.sum(axis=1)
    P   = (A / deg[:, None])

    # Stationary distribution  π  (undirected ⇒ π_i ∝ degree)
    pi  = deg / deg.sum()                         # shape (N,)

    # Fundamental matrix  Z = (I − P + 1πᵀ)⁻¹
    I   = np.eye(N)
    Z   = np.linalg.inv(I - P + np.outer(np.ones(N), pi))

    # Broadcast formula  H_{j→i} = (Z_{ii} − Z_{ji}) / π_i
    diagZ = np.diag(Z)                            # length-N vector
    MFPT  = (diagZ[None, :] - Z) / pi             # shape (N,N)

    # Closeness: sum *columns* (sources j) that end in i
    denom = MFPT.sum(axis=0)                      # length-N
    rwcc  = np.where(denom > 0, (N - 1) / denom, 0.0)

    return rwcc

#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# def information_centrality(G):
#     """
#     Computes the Information Centrality for all nodes in the graph G.
    
#     Parameters:
#         G (networkx.Graph): An undirected graph.
    
#     Returns:
#         np.array: A numpy array where each element corresponds to the information centrality of a node.
#     """
#     # Compute the Laplacian matrix (convert sparse matrix to dense)
#     L = laplacian_matrix(G).toarray()

   
#     #L = L.toarray()  # Convert to dense format using .toarray() if sparse
# # Convert to dense format using .toarray()
#     N = len(G.nodes())
    
#     # Create the all-ones matrix J
#     J = np.ones((N, N))
    
#     # Compute matrix C
#     C = np.linalg.inv(L + J)
    
#     # Compute Information Centrality for each node
#     IC_values = np.zeros(N)
#     trace_C = np.trace(C)
    
#     for i in range(N):
#         sum_Cjj = np.sum(np.diag(C))
#         sum_Cij = np.sum(C[i, :])
#         IC_values[i] = 1 / (C[i, i] - ((sum_Cjj - 2 * sum_Cij) / N))
    
#     return IC_values
# #+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++


def information_centrality(G):
    """
    Computes the Information Centrality for all nodes in a connected undirected graph G.
    
    This version uses the Moore–Penrose pseudoinverse of the Laplacian matrix.
    
    The Information Centrality (IC) of node i is defined as:
    
        IC(i) = 1 / ( (1/n) * sum_{j=1}^{n} (l^+_{ii} + l^+_{jj} - 2 * l^+_{ij}) )
    
    where L^+ is the pseudoinverse of the Laplacian L of G, and n is the number of nodes.
    
    Parameters:
        G (networkx.Graph): A connected, undirected graph.
    
    Returns:
        np.array: A numpy array of information centrality values for each node.
    """
    # Number of nodes
    n = len(G.nodes())
    
    # Compute the Laplacian matrix of G as a dense array.
    # The Laplacian L is defined as D - A where D is the degree matrix and A is the adjacency matrix.
    L = nx.laplacian_matrix(G).toarray()
    
    # Compute the Moore–Penrose pseudoinverse of L.
    # This is more stable than directly inverting (L + J), and it correctly handles the singularity of L.
    L_pinv = np.linalg.pinv(L)
    
    # Precompute the diagonal of L_pinv
    diag = np.diag(L_pinv)
    
    # Initialize the information centrality values array.
    IC_values = np.zeros(n)
    
    # For each node i, compute the denominator:
    #   denom_i = (1/n) * sum_{j=1}^{n} (L_pinv[i,i] + L_pinv[j,j] - 2 * L_pinv[i,j])
    # Then, set IC(i) = 1 / denom_i.
    for i in range(n):
        sum_terms = 0.0
        for j in range(n):
            sum_terms += diag[i] + diag[j] - 2 * L_pinv[i, j]
        denom = sum_terms / n
        
        # If (due to numerical issues) denom is nonpositive, set information centrality to 0.
        if denom <= 0:
            IC_values[i] = 0
        else:
            IC_values[i] = 1 / denom
    
    return IC_values

# eigenvector_centrality

def EC(G, tol=1e-6, max_iter=100):
    """
    Computes the eigenvector centrality for all nodes in graph G using power iteration.
    
    :param G: NetworkX graph (weighted or unweighted)
    :param tol: Tolerance for convergence (default: 1e-6)
    :param max_iter: Maximum iterations before stopping (default: 100)
    :return: A NumPy array containing the eigenvector centrality of each node
    """
    ec_dict = nx.eigenvector_centrality_numpy(G, weight="weight")  # Uses NumPy for fast computation
    ec_vector = np.array([ec_dict[node] for node in G.nodes()])  # Convert to NumPy array
    return ec_vector

# Katz Centrality

def KC(G, alpha=None, beta=1.0):
    """
    Computes the Katz Centrality for all nodes in the graph G.
    
    Parameters:
        G (networkx.Graph): An undirected graph.
        alpha (float, optional): Attenuation factor, must be less than 1/lambda_max.
        beta (float): Exogenous factor (default is 1.0).
    
    Returns:
        np.array: A numpy array where each element corresponds to the Katz centrality of a node.
    """
    # Compute adjacency matrix
    A = nx.to_numpy_array(G)
    N = len(G.nodes())
    
    # Compute largest eigenvalue
    eigvals = np.linalg.eigvals(A)
    lambda_max = max(abs(eigvals))
    
    # Set alpha if not provided (default to 0.85 / lambda_max for convergence)
    if alpha is None:
        alpha = 0.85 / lambda_max
    
    # Compute Katz centrality
    I = np.eye(N)
    ones_vector = np.ones(N) * beta
    x = np.linalg.inv(I - alpha * A) @ ones_vector
    
    return x





def PC(G, alpha=0.85, beta=None): # page rank centrality
    """
    PageRank centrality solved as (I - α Pᵀ) x = (1-α) β

    Returns
    -------
    np.ndarray
        PageRank scores in the order list(G.nodes())  (sum = 1)
    """
    nodes = list(G.nodes())
    n     = len(nodes)

    # Adjacency → row-stochastic P
    A = nx.to_numpy_array(G, nodelist=nodes, dtype=float)
    out_deg = A.sum(axis=1)
    dangling = (out_deg == 0)
    A[dangling] = 1.0                      # each dangling node points to all
    out_deg[dangling] = n
    P = A / out_deg[:, None]               # stochastic matrix

    # Teleportation vector
    if beta is None:
        beta = np.ones(n) / n
    else:
        beta = np.asarray(beta, dtype=float)
        beta /= beta.sum()

    # Solve linear system
    M   = np.eye(n) - alpha * P.T
    rhs = (1 - alpha) * beta
    x   = np.linalg.solve(M, rhs)

    # Numerical tidy-up
    x[x < 0] = 0.0
    x /= x.sum()
    return x



# def PC(G, alpha=0.85, beta=None):
#     """
#     Computes the PageRank Centrality for all nodes in the graph G using the matrix formulation.
    
#     Parameters:
#         G (networkx.Graph): A directed or undirected graph.
#         alpha (float): Damping factor (default is 0.85).
#         beta (np.array, optional): Custom teleportation vector. If None, defaults to uniform.
    
#     Returns:
#         np.array: A numpy array where each element corresponds to the PageRank centrality of a node.
#     """
#     # Compute adjacency matrix
#     A = nx.to_numpy_array(G)
#     N = len(G.nodes())
    
#     # Compute degree matrix D
#     D = np.diag(A.sum(axis=1))
    
#     # Compute inverse of D
#     D_inv = np.linalg.inv(D)
    
#     # Compute the transition matrix
#     M = np.eye(N) - alpha * D_inv @ A
    
#     # Teleportation vector beta (uniform if not provided)
#     if beta is None:
#         beta = np.ones(N) / N

#     # Solve for PageRank vector
#     #PR =  np.linalg.inv(M) @ (I- alpha)*beta 
#     PR = np.linalg.inv(M) @ ((1 - alpha) * beta)

#     return PR


# def PC_pagerank(G, alpha=0.85, beta=None, tol=1e-6, max_iter=100):
#     """
#     Computes PageRank centrality using NetworkX's power iteration method.
    
#     Parameters:
#         G (networkx.Graph): A directed or undirected graph.
#         alpha (float): Damping factor (default = 0.85).
#         beta (np.array or None): Optional personalization/teleportation vector.
#                                  If None, uniform teleportation is used.
#         tol (float): Convergence tolerance (default = 1e-6).
#         max_iter (int): Maximum number of iterations (default = 100).
    
#     Returns:
#         np.array: NumPy array of PageRank values in node order.
#     """
#     if beta is not None:
#         # Convert array to dictionary {node: value}
#         personalization = {node: float(beta[i]) for i, node in enumerate(G.nodes())}
#     else:
#         personalization = None

#     # Compute PageRank with power iteration
#     pr_dict = nx.pagerank(G, alpha=alpha, personalization=personalization,
#                           tol=tol, max_iter=max_iter)

#     # Convert result to a NumPy array in node order
#     pr_vector = np.array([pr_dict[node] for node in G.nodes()])
    
#     return pr_vector




#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
#@@@ we add 7 new centrality's to better underestand the behavior of our system 
#@@@ down new centrality function 
#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

def leverage_centrality(G, weight=None): # Leverage centrality
    """
    Leverage centrality for an undirected NetworkX graph.
    
    Parameters
    ----------
    G : networkx.Graph
        The input graph (undirected).  If `weight` is None the function
        uses the binary degree; otherwise it uses the edge attribute
        specified by `weight` as weights (node strength).
    weight : str or None, optional  (default: None)
        Name of the edge attribute to use as weight.  Pass None for
        unweighted (binary) degrees.

    Returns
    -------
    lc : np.ndarray
        NumPy array of leverage-centrality values ordered as `list(G.nodes())`.
    """
    nodes = list(G.nodes())

    deg = np.array([G.degree(node,weight=weight) for node in nodes],dtype=
                   float)
    
    lc_vals =np.zeros_like(deg)
    for idx,node in enumerate(nodes) :
        d_i= deg[idx]
        if d_i == 0 : # we remove isloated node from our network but this code just for recheck
            lc_vals[idx]=0.0 
            continue  
        
        neighbour_idx = [nodes.index(n) for n in G.neighbors(node)]
        d_j= deg[neighbour_idx]
        lc_vals[idx] = ((d_i - d_j) / (d_i + d_j)).mean()
    return lc_vals
    



#### the problem of down function is use sorted order for nodes but we can use down method with node list
# def influence_centrality(G):
    
#     """
#     Compute Influence Centrality for all nodes in the graph.aaa

#     Parameters:
#     G (networkx.Graph): An undirected networkx graph.

#     Returns:
#     np.array: A vector where the i-th element is the influence centrality of node i.
#     """

#     N = G.number_of_nodes()
#     influence = np.zeros(N)  # Initialize a vector of zeros
#     degrees = np.array([d for _, d in sorted(G.degree())])  # Get degrees in node order

#     for i, node in enumerate(sorted(G.nodes())):
#         d_i = degrees[i]
#         if d_i == 0:
#             continue  # Influence remains 0 for isolated nodes

#         sum_neighbors = sum((d_i - degrees[j]) / (d_i + degrees[j]) for j in G.neighbors(node))
#         influence[i] = (1 / d_i) * sum_neighbors

#     return influence

def influence_centrality(G):
    nodes = list(G); deg = dict(G.degree())
    vals = np.zeros(len(nodes))
    for i, v in enumerate(nodes):
        d_i = deg[v]
        if d_i == 0: continue
        s = 0.0
        for u in G.neighbors(v):
            d_j = deg[u]
            denom = d_i + d_j
            if denom > 0:
                s += (d_i - d_j)/denom
        vals[i] = s / d_i
    return vals



def laplacian_centrality(G, weight=None, norm=False): # Laplacian centrality
    """
    Laplacian centrality (Qi, Fuller & Wu 2012) for an undirected NetworkX graph.

    Parameters
    ----------
    G : networkx.Graph
        Undirected (weighted or unweighted) graph.
    weight : str or None, optional (default = None)
        Name of edge-attribute to use as weight.  None ⇒ binary adjacency.
    norm : bool, optional (default = False)
        If True, divide each LC_i by the graph’s Laplacian energy.

    Returns
    -------
    lc : np.ndarray
        NumPy vector of Laplacian-centrality values in node order list(G.nodes()).
    """
    nodes = list(G.nodes())

    node_number = len(nodes)
    A = nx.to_numpy_array(G,nodelist=nodes,weight=weight,dtype=float)
    laplacian_list=np.zeros(node_number,dtype=float)


    # unweighted

    if np.array_equal(A,A.astype(bool)) : # for checking our netwroks unweughted 
        degree=A.sum(axis=1)
        for i in range(node_number):
            neighber=A[i] > 0 
            laplacian_list[i] = degree[i]**2+degree[i]+2*degree[neighber].sum() # use approximation that we have for laplacian centrality 
    
        # weighted formulation 
    else:
        for i in range(node_number):
            NWC = np.square(A[i]).sum()
            nei = np.nonzero(A[i] > 0)[0]

            NWE = 0.0
            for j in nei:
                NWE += A[i, j] * A[:, j].sum() - A[i, j]**2

            NWM = 0.0
            for a in range(len(nei)-1):
                for b in range(a+1, len(nei)):
                    j, k = nei[a], nei[b]
                    NWM += A[i, j] * A[i, k]

            laplacian_list[i] = 2*NWE + 2*NWM + 4*NWC


    
        #  normalisation its optional !
    if norm:
        L = np.diag(A.sum(axis=1)) - A
        lap_energy = np.square(eigvals(L)).sum().real
        laplacian_list = laplacian_list / lap_energy if lap_energy > 0 else laplacian_list

    return laplacian_list



def h_index(input_data):
    """
    Hirsch-style H-index centrality.

    • If `input_data` is a 1-D array-like ➜ returns one scalar.
    • If it is a 2-D adjacency matrix or a NetworkX Graph ➜ returns a
      NumPy vector whose i-th entry is the H-index of node i.
    """
    # ---------- 1-D VECTOR branch ----------------------------------
    if np.ndim(input_data) == 1 and not isinstance(input_data, nx.Graph):
        vec  = np.asarray(input_data, dtype=float)
        num  = len(vec)
        hval = max(min(j, np.sum(vec >= j)) for j in range(1, num + 1))
        return hval

    # ---------- convert to dense adjacency -------------------------
    if isinstance(input_data, nx.Graph):
        A = nx.to_numpy_array(input_data, weight=None, dtype=float)
    else:
        A = np.asarray(input_data, dtype=float)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError("Adjacency must be a square 2-D matrix.")

    strength = A.sum(axis=1)                # degree or weighted strength
    N        = len(strength)
    H        = np.zeros(N, dtype=int)

    for i in range(N):
        neigh_deg  = strength[A[i] > 0]     # degrees of neighbours
        m          = len(neigh_deg)
        H[i] = max(min(j, np.sum(neigh_deg >= j)) for j in range(1, m + 1))

    return H




def subgraph_centrality(G, *, weight=None, directed_mode="raw"):
    """
    Subgraph centrality SC_i = [exp(A)]_ii   (Estrada & Rodríguez-Velázquez 2005)

    Parameters
    ----------
    G : networkx.Graph or DiGraph
        The input graph (weighted/unweighted, directed/undirected).
    weight : str or None, optional  (default: None)
        Edge-attribute name used as weight; None → binary adjacency.
    directed_mode : {"raw", "hermitian"}, optional
        • "raw"      – use exp(A) directly (counts direction-respecting walks).  
        • "hermitian"– build bipartite lift B=[[0,A],[Aᵀ,0]] (Estrada & Hatano 2008).

    Returns
    -------
    sc : np.ndarray
        NumPy array of subgraph-centrality values in node order list(G.nodes()).
    """
    nodes = list(G.nodes())
    A     = nx.to_numpy_array(G, nodelist=nodes, weight=weight, dtype=float)

    if not G.is_directed():
        sc = np.diag(expm(A))                        # undirected (symmetric)
        return sc

    # ---------- directed graphs ---------------------------------------
    if directed_mode == "raw":
        sc = np.diag(expm(A))                        # asym exp still well-defined
        return sc

    if directed_mode == "hermitian":
        n  = len(nodes)
        B  = np.zeros((2 * n, 2 * n), dtype=float)
        B[:n,  n:] = A
        B[n:, :n] = A.T
        sc = np.diag(expm(B))[:n]                    # out-copy diagonal
        return sc

    raise ValueError('directed_mode must be "raw" or "hermitian"')


def total_communicability(G, *, weight=None, sparse_cutoff=400):
    """
    Total Communicability (Estrada & Higham 2010).

        TCC_i = [exp(A) · 1]_i

    where  A  is the weighted (possibly directed) adjacency matrix.

    Parameters
    ----------
    G : networkx.Graph or DiGraph
    weight : str or None, optional
        Edge attribute to use as weight (None ⇒ unweighted).
    sparse_cutoff : int, optional
        If number of nodes > sparse_cutoff and SciPy with expm_multiply
        is available, use the sparse Krylov method; otherwise fall back
        to a dense exponential.

    Returns
    -------
    np.ndarray
        Total communicability values in node order list(G.nodes()).
    """
    # ---------- optional SciPy backend -------------------------------
    try:
        from scipy.sparse import csr_matrix
        from scipy.sparse.linalg import expm_multiply
        from scipy.linalg import expm
        HAVE_SCIPY = True
    except ImportError:
        HAVE_SCIPY = False

    nodes = list(G.nodes())
    N     = len(nodes)
    A     = nx.to_numpy_array(G, nodelist=nodes, weight=weight,
                              dtype=float)

    # ---------- sparse fast path (if big and SciPy present) ----------
    if HAVE_SCIPY and N > sparse_cutoff:
        A_csr = csr_matrix(A)
        ones  = np.ones(N)
        tcc   = expm_multiply(A_csr, ones)       # O(m·k) Krylov series
        return tcc

    # ---------- dense fallback --------------------------------------
    if HAVE_SCIPY:
        from scipy.linalg import expm
        expA = expm(A)                           # O(N^3) dense expon.
    else:
        # pure-NumPy series up to k=20 (sufficient for ||A|| ≤ 6)
        expA = np.zeros_like(A)
        term = np.eye(N)
        for k in range(20):
            expA += term
            term  = term @ A / (k + 1)
            if np.max(term) < 1e-12:
                break

    return expA @ np.ones(N)



def participation_coefficient(
        G, partition=None, *, weight=None, mode="total"):
    """
    Participation Coefficient  PC_i  (Guimerà & Amaral 2005).

    If `partition` is None the routine detects communities automatically:
      (i) Louvain if available  →  list of sets
      (ii) greedy modularity    →  list of sets
      (iii) fallback: one big module

    Parameters
    ----------
    G : networkx.Graph or DiGraph
    partition : None | dict {node: module_id} | iterable[set]
        Community assignment.  None ⇒ detect internally.
    weight : str or None
        Edge-attribute used as weight (None ⇒ 1.0).
    mode : {"total","out","in"}
        For DiGraphs choose edge direction; ignored for undirected graphs.

    Returns
    -------
    np.ndarray   shape (N,)
        Participation-coefficient values in the order `list(G.nodes())`.
    """
    # ---------- build partition dict ---------------------------------
    if partition is None:
        # try Louvain
        try:
            from networkx.algorithms.community import louvain_communities
            comms = louvain_communities(G, weight=weight, seed=1)
        except Exception:
            # greedy fallback
            try:
                from networkx.algorithms.community import greedy_modularity_communities
                comms = greedy_modularity_communities(G, weight=weight)
            except Exception:
                comms = [set(G.nodes())]        # single community

        partition = {}
        for cid, com in enumerate(comms):
            for v in com:
                partition[v] = cid

    elif isinstance(partition, dict):
        pass                                     # already OK
    else:  # iterable of sets
        partition = {v: cid
                     for cid, com in enumerate(partition)
                     for v   in com}

    # ---------- main PC computation ----------------------------------
    nodes = list(G.nodes())
    M     = max(partition.values()) + 1
    PC    = np.zeros(len(nodes), dtype=float)

    for idx, v in enumerate(nodes):
        chunk = np.zeros(M, dtype=float)

        if G.is_directed():
            if mode in ("out", "total"):
                for nbr, data in G[v].items():
                    chunk[partition[nbr]] += data.get(weight, 1.0)
            if mode in ("in",  "total"):
                for nbr, data in G.pred[v].items():
                    chunk[partition[nbr]] += data.get(weight, 1.0)
        else:
            for nbr, data in G[v].items():
                chunk[partition[nbr]] += data.get(weight, 1.0)

        s = chunk.sum()
        PC[idx] = 1.0 - (chunk / s).dot(chunk / s) if s > 0 else 0.0

    return PC



def communicability_betweenness(
        G,
        *,
        weight=None,
        directed_mode="raw",          # "raw" or "sym"
        include_diagonal=False,       # normaliser choice
        sparse_cutoff=400):
    """
    CBC_i  =  (1 / C0) · Σ_{p≠i,q≠i,p≠q}  ( G_{pi}·G_{iq} / G_{pq} )
    with  G = exp(A).

    Parameters
    ----------
    G : nx.Graph or DiGraph
    weight : str or None            edge-attribute for weights
    directed_mode : {"raw","sym"}   "sym" → use (A+Aᵀ)/2
    include_diagonal : bool         True  → C0 = Σ_{pq} G_{pq}
                                     False → C0 = Σ_{p≠q} G_{pq}
    sparse_cutoff : int             >400 nodes → dense SciPy expm

    Returns
    -------
    np.ndarray  CBC values aligned with list(G.nodes()).
    """
    nodes = list(G)
    A = nx.to_numpy_array(G, nodelist=nodes, weight=weight, dtype=float)

    if G.is_directed() and directed_mode == "sym":
        A = 0.5*(A + A.T)

    N = len(nodes)

    # ---- communicability matrix e^A ---------------------------------
    try:
        from scipy.linalg import expm          # SciPy present
        expA = expm(A) if N > 1 else np.exp(A) # 1×1 shortcut
    except ImportError:                        # tiny fallback (series)
        expA = np.eye(N)
        term = np.eye(N)
        for k in range(1, 20):
            term = term @ A / k
            expA += term
            if np.max(term) < 1e-13:
                break

    # ---- total communicability for normalisation --------------------
    if include_diagonal:
        C0 = expA.sum()
    else:
        C0 = expA.sum() - np.trace(expA)

    CBC = np.zeros(N)
    mask_template = np.ones((N, N), bool)
    np.fill_diagonal(mask_template, False)

    for i in range(N):
        numer  = np.outer(expA[:, i], expA[i, :])
        ratio  = np.zeros_like(expA)
        nz     = expA > 0
        ratio[nz] = numer[nz] / expA[nz]           # safe divide

        # mask p=i, q=i, p=q
        mask = mask_template.copy()
        mask[i, :] = mask[:, i] = False
        CBC[i] = ratio[mask].sum() / C0

    return CBC



def stress_centrality(
        G, *,
        weight=None,
        ordered=None):          # True=ordered, False=unordered, None=auto
    """
    Stress centrality (Shimbel 1953) with explicit ordered/unordered option.

    Parameters
    ----------
    G : nx.Graph or DiGraph
    weight : str or None
        Positive edge-attribute to use as length; None ⇒ unweighted.
    ordered : bool or None
        • True  – count every ordered pair (s,t)  (needed for directed nets)  
        • False – count each unordered pair once (common in undirected papers)  
        • None  – automatic: directed→True, undirected→False.

    Returns
    -------
    np.ndarray  stress values in node order list(G.nodes()).
    """
    if ordered is None:
        ordered = G.is_directed()

    nodes   = list(G)
    stress  = dict.fromkeys(nodes, 0.0)

    # -----------------------------------------------------------------
    # helper: single-source shortest paths ----------------------------
    # -----------------------------------------------------------------
    for s in nodes:
        # predecessors, path counts σ, stack S
        P = defaultdict(list)
        sigma = dict.fromkeys(nodes, 0.0)
        sigma[s] = 1.0
        S = []

        if weight is None:                  # ---------- BFS -----------
            dist   = dict.fromkeys(nodes, -1)
            dist[s] = 0
            Q = deque([s])

            while Q:
                v = Q.popleft()
                S.append(v)
                for w in G[v]:
                    if dist[w] < 0:         # first time seen?
                        dist[w] = dist[v] + 1
                        Q.append(w)
                    if dist[w] == dist[v] + 1:   # on a shortest path
                        sigma[w] += sigma[v]
                        P[w].append(v)

        else:                               # ---------- Dijkstra ------
            dist = {}
            seen = {s: 0.0}
            Q    = [(0.0, s)]

            while Q:
                (d, v) = heapq.heappop(Q)
                if v in dist:               # already final
                    continue
                dist[v] = d
                S.append(v)
                for w, edata in G[v].items():
                    vw_len = float(edata.get(weight, 1.0))
                    d2 = d + vw_len
                    if w not in seen or d2 < seen[w]:
                        seen[w] = d2
                        heapq.heappush(Q, (d2, w))
                        sigma[w] = 0.0
                        P[w]     = []
                    if w not in dist and abs(seen[w] - d2) < 1e-12:
                        sigma[w] += sigma[v]
                        P[w].append(v)

        # -----------------------------------------------------------------
        # accumulation phase (Brandes, stress variant)
        # -----------------------------------------------------------------
        delta = dict.fromkeys(nodes, 0.0)
        while S:
            w = S.pop()
            for v in P[w]:
                delta[v] += sigma[v] * (1.0 + delta[w])
            if w != s:
                stress[w] += delta[w]

    # -----------------------------------------------------------------
    # convert to list order & normalise if unordered requested
    # -----------------------------------------------------------------
    vec = np.array([stress[v] for v in nodes], dtype=float)

    # For undirected graphs ordered counting double-counts every pair.
    if (not ordered) and (not G.is_directed()):
        vec = vec / 2.0

    return vec



def kshell_centrality(
        G,
        *,
        weight=None,
        alpha=1.0,
        beta=1.0,
        directed_mode="sym"):
    """
    k-Shell / k-core index for every node.

    Parameters
    ----------
    G : nx.Graph or DiGraph
    weight : str or None
        • None → standard unweighted k-core.  
        • str  → use that edge attribute and Garas weighted degree.
    alpha, beta : float ≥ 0
        Exponents in weighted-degree  k' = [k^α (Σ w)^β]^{1/(α+β)}.
    directed_mode : {"sym","raw"}
        For DiGraph:  
        • "sym" – treat as undirected (default).  
        • "raw" – use in+out degree / strength.

    Returns
    -------
    np.ndarray  k_s values aligned with list(G.nodes())  (dtype=int).
    """
    # -----------------------------------------------------------------
    # A) ordinary unweighted case – just call NetworkX core_number
    # -----------------------------------------------------------------
    if weight is None:
        ks = nx.core_number(G)
        return np.array([ks[v] for v in G.nodes()], dtype=int)

    # -----------------------------------------------------------------
    # B) weighted case  (Garas et al. peeling)
    # -----------------------------------------------------------------
    # choose graph view for degree/strength calculation
    H = G.to_undirected() if (G.is_directed() and directed_mode == "sym") else G
    nodes = set(H.nodes())
    ks    = {}                       # final k-shell index

    # helper: compute weighted degree for all current nodes
    def compute_kprime(sub_nodes):
        k_deg = {v: H.degree(v) for v in sub_nodes}
        k_wt  = {
            v: sum(H.edges[v, u].get(weight, 1.0) for u in H.neighbors(v))
            for v in sub_nodes
        }
        return {
            v: (k_deg[v] ** alpha * k_wt[v] ** beta) ** (1.0 / (alpha + beta))
            if k_deg[v] > 0 else 0.0
            for v in sub_nodes
        }

    kprime = compute_kprime(nodes)
    current_shell = 1

    while nodes:
        removed_this_round = True
        while removed_this_round:
            removed_this_round = False
            to_remove = [v for v in nodes if kprime[v] <= current_shell + 1e-12]
            if to_remove:
                removed_this_round = True
                for v in to_remove:
                    ks[v] = current_shell
                    nodes.discard(v)
                    for u in list(H.neighbors(v)):
                        if u in nodes:
                            w = H.edges[v, u].get(weight, 1.0)
                            # decrease neighbour degree/strength counts
                            H.remove_edge(v, u)
                kprime = compute_kprime(nodes)
        current_shell += 1

    return np.array([ks[v] for v in G.nodes()], dtype=int)













#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
#@@@ this is code for compute all centrality in one function 1
#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

# Function to compute centralities
# this Fucntion compute all centralities for graph G !!!

#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
#----------------------------------------------------------------------------------------------------
#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
#----------------------------------------------------------------------------------------------------

# def compute_centralities_safe(G):
#     centralities = {
#         "DC":            DC(G),                         # Degree
#         "Influence":     influence_centrality(G),
#         "BC":            BC(G),                         # Shortest-path betweenness
#         "RW Betweenness": random_walk_betweenness(G),
#         "Bridge":        bridge_centrality(G),
#         "CC":            CC(G),                         # Closeness
#         "CC MFPT":       closeness_centrality_mfpt(G),  # RW closeness
#         "Information":   information_centrality(G),
#         "EC":            EC(G),                         # Eigenvector
#         "KC":            KC(G),                         # Katz
#         "PC":            PC(G),                         # PageRank
#         # ---------------  NEW  ----------------------------------------
#         "Leverage":      leverage_centrality(G),        # local hub-contrast
#         "Laplacian":     laplacian_centrality(G),       # impact on Laplacian energy
#         "H-index":       h_index(G),                    # Hirsch neighbourhood index
#         "subgraph":      subgraph_centrality(G),
#         "total_communicability" : total_communicability(G, weight=None, sparse_cutoff=400),
#         "participation_coefficient" : participation_coefficient(G, weight=None, mode="total"),
#         "communicability_betweenness" :communicability_betweenness(G,weight=None,directed_mode="raw",include_diagonal=False), # normaliser choicesparse_cutoff=400
#         "stress_centrality" : stress_centrality(G,weight=None,ordered=None),
#         "kshell_centrality" : kshell_centrality(G,weight=None,alpha=1.0,beta=1.0,directed_mode="sym"),
     
#     }

#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
#----------------------------------------------------------------------------------------------------
#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
#----------------------------------------------------------------------------------------------------

def compute_centralities_safe(G):
    centralities = {
        "DC":            DC(G),                         # Degree
        "Influence":     influence_centrality(G),
        "BC":            BC(G),                         # Shortest-path betweenness
        "RW B": random_walk_betweenness(G), # random_walk_betweenness
        "Bridge":        bridge_centrality(G),    # bridge_centrality
        "CC":            CC(G),                         # Closeness
        "CC MFPT":       closeness_centrality_mfpt(G),  # RW closeness
        "Information":   information_centrality(G),     # information_centrality
        "EC":            EC(G),                         # Eigenvector
        "KC":            KC(G),                         # Katz
        "PC":            PC(G),                         # PageRank
        # ---------------  NEW  ----------------------------------------
        "Leverage":      leverage_centrality(G),        # local hub-contrast
        "Laplacian":     laplacian_centrality(G),       # impact on Laplacian energy
        "H-index":       h_index(G),                    # Hirsch neighbourhood index
        "subgraph":      subgraph_centrality(G),        # subgraph_centrality
        "total_c" : total_communicability(G, weight=None, sparse_cutoff=400), # total_communicability
        "participation" : participation_coefficient(G, weight=None, mode="total"), # participation_coefficient
        "communicability" :communicability_betweenness(G,weight=None,directed_mode="raw",include_diagonal=False),# communicability_betweenness # normaliser choicesparse_cutoff=400 
        "stress" : stress_centrality(G,weight=None,ordered=None),
        "kshell" : kshell_centrality(G,weight=None,alpha=1.0,beta=1.0,directed_mode="sym"),
     
    }



    # Compute Katz centrality with a safer approach
    try:
        alpha_safe = 0.9 / max(abs(np.linalg.eigvals(nx.to_numpy_array(G))))
        centralities["KC"] = nx.katz_centrality(G, alpha=alpha_safe, beta=1.0, max_iter=1000, tol=1e-6)
    except (nx.PowerIterationFailedConvergence, np.linalg.LinAlgError):
        print("Katz centrality failed for this graph, skipping it.")
        centralities["KC"] = {node: np.nan for node in G.nodes()}
    centralities = {key: pd.Series(value) for key, value in centralities.items()}
    
    return pd.DataFrame(centralities)





#     # Compute Katz centrality with a safer approach
#     try:
#         alpha_safe = 0.9 / max(abs(np.linalg.eigvals(nx.to_numpy_array(G))))
#         centralities["KA"] = nx.katz_centrality(G, alpha=alpha_safe, beta=1.0, max_iter=1000, tol=1e-6)
#     except (nx.PowerIterationFailedConvergence, np.linalg.LinAlgError):
#         print("Katz centrality failed for this graph, skipping it.")
#         centralities["KA"] = {node: np.nan for node in G.nodes()}
#     centralities = {key: pd.Series(value) for key, value in centralities.items()}
    
#     return pd.DataFrame(centralities)


def  compute_centralities(G):
    A = nx.to_numpy_array(G)
    centralities = {
        "DC":            DC(G),                         # Degree
        "Influence":     influence_centrality(G),
        "BC":            BC(G),                         # Shortest-path betweenness
        "RW Betweenness": random_walk_betweenness(G), # random_walk_betweenness
        "Bridge":        bridge_centrality(G),    # bridge_centrality
        "CC":            CC(G),                         # Closeness
        "CC MFPT":       closeness_centrality_mfpt(G),  # RW closeness
        "Information":   information_centrality(G),     # information_centrality
        "EC":            EC(G),                         # Eigenvector
        "KC":            KC(G),                         # Katz
        "PC":            PC(G),                         # PageRank
        # ---------------  NEW  ----------------------------------------
        "Leverage":      leverage_centrality(G),        # local hub-contrast
        "Laplacian":     laplacian_centrality(G),       # impact on Laplacian energy
        "H-index":       h_index(G),                    # Hirsch neighbourhood index
        "subgraph":      subgraph_centrality(G),        # subgraph_centrality
        "total_c" : total_communicability(G, weight=None, sparse_cutoff=400), # total_communicability
        "participation" : participation_coefficient(G, weight=None, mode="total"), # participation_coefficient
        "communicability" :communicability_betweenness(G,weight=None,directed_mode="raw",include_diagonal=False),# communicability_betweenness # normaliser choicesparse_cutoff=400 
        "stress" : stress_centrality(G,weight=None,ordered=None),
        "kshell" : kshell_centrality(G,weight=None,alpha=1.0,beta=1.0,directed_mode="sym"),
     
    }



    # Compute Katz centrality with a safer approach
    try:
        alpha_safe = 0.9 / max(abs(np.linalg.eigvals(A)))
        centralities["KC"] = nx.katz_centrality(G, alpha=alpha_safe, beta=1.0, max_iter=1000, tol=1e-6)
    except (nx.PowerIterationFailedConvergence, np.linalg.LinAlgError):
        print("Katz centrality failed for this graph, skipping it.")
        centralities["KC"] = {i: np.nan for i in range(A.shape[0])}
    
    centralities_matrix = np.column_stack([list(value) for value in centralities.values()])
    return centralities_matrix.T





def natural_visibility_graph(series):
    y = np.asarray(series, dtype=float)
    N = len(y)
    G = nx.Graph()
    G.add_nodes_from(range(N))
    for i in range(N - 1):
        for j in range(i + 1, N):
            visible = True
            slope = (y[j] - y[i]) / (j - i)
            for k in range(i + 1, j):
                if y[k] >= y[i] + slope * (k - i):
                    visible = False
                    break
            if visible:
                G.add_edge(i, j)
    return G


def horizontal_visibility_graph(series):
    y = np.asarray(series, dtype=float)
    N = len(y)
    G = nx.Graph()
    G.add_nodes_from(range(N))
    for i in range(N - 1):
        yi = y[i]
        for j in range(i + 1, N):
            yj = y[j]
            threshold = min(yi, yj)
            visible = True
            for k in range(i + 1, j):
                if y[k] >= threshold:
                    visible = False
                    break
            if visible:
                G.add_edge(i, j)
    return G