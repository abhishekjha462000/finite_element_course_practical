import numpy as np
from .reference_elements import ReferenceInterval, ReferenceTriangle

np.seterr(invalid="ignore", divide="ignore")


def lagrange_points(cell, degree):
    """Construct the locations of the equispaced Lagrange nodes on cell.

    :param cell: the :class:`~.reference_elements.ReferenceCell`
    :param degree: the degree of polynomials for which to construct nodes.

    :returns: a rank 2 :class:`~numpy.array` whose rows are the
        coordinates of the nodes.

    The implementation of this function is left as an :ref:`exercise
    <ex-lagrange-points>`.

    """

    points = []

    for d in range(cell.dim + 1):
        for e in range(len(cell.topology[d])):
            if d == 0:
                points.append(cell.vertices[e])
                
            elif d == 1 and degree >= 2:
                v0_idx, v1_idx = cell.topology[1][e]
                v0 = np.array(cell.vertices[v0_idx])
                v1 = np.array(cell.vertices[v1_idx])
                
                for k in range(1, degree):
                    points.append(v0 + (k / degree) * (v1 - v0))
                    
            elif d == 2 and degree >= 3:
                v0_idx, v1_idx, v2_idx = cell.topology[2][e]
                v0 = np.array(cell.vertices[v0_idx])
                v1 = np.array(cell.vertices[v1_idx])
                v2 = np.array(cell.vertices[v2_idx])
                
                for j in range(1, degree):
                    for i in range(1, degree - j):
                        points.append(v0 + (i / degree) * (v1 - v0) + (j / degree) * (v2 - v0))

    return np.array(points)

def vandermonde_matrix(cell, degree, points, grad=False):
    """Construct the generalised Vandermonde matrix for polynomials of the
    specified degree on the cell provided.

    :param cell: the :class:`~.reference_elements.ReferenceCell`
    :param degree: the degree of polynomials for which to construct the matrix.
    :param points: a list of coordinate tuples corresponding to the points.
    :param grad: whether to evaluate the Vandermonde matrix or its gradient.

    :returns: the generalised :ref:`Vandermonde matrix <sec-vandermonde>`
    """
    points = np.asarray(points)
    v_columns = []
    
    if cell.dim == 1:
        # Extract x coordinates and force them to be floats
        x = points[:, 0].astype(float)
        
        for i in range(degree + 1):
            if not grad:
                v_columns.append(x**i)
            else:
                # Gradient: dx = i * x^(i-1)
                dx = np.nan_to_num(i * x**(i - 1))
                v_columns.append(dx.reshape(-1, 1))
                
    elif cell.dim == 2:
        # Extract x and y coordinates and force them to be floats
        x = points[:, 0].astype(float)
        y = points[:, 1].astype(float)
        
        for i in range(degree + 1):
            for j in range(i + 1):
                p_x = i - j
                p_y = j
                
                if not grad:
                    v_columns.append((x**p_x) * (y**p_y))
                else:
                    # Partial derivatives w.r.t x and y
                    dx = np.nan_to_num(p_x * x**(p_x - 1) * y**p_y)
                    dy = np.nan_to_num(p_y * x**p_x * y**(p_y - 1))
                    v_columns.append(np.column_stack((dx, dy)))
                
    if not grad:
        return np.column_stack(v_columns)
    else:
        return np.stack(v_columns, axis=1)
    
class FiniteElement(object):
    def __init__(self, cell, degree, nodes, entity_nodes=None):
        """A finite element defined over cell.

        :param cell: the :class:`~.reference_elements.ReferenceCell`
            over which the element is defined.
        :param degree: the
            polynomial degree of the element. We assume the element
            spans the complete polynomial space.
        :param nodes: a list of coordinate tuples corresponding to
            point evaluation node locations on the element.
        :param entity_nodes: a dictionary of dictionaries such that
            entity_nodes[d][i] is the list of nodes associated with
            entity `(d, i)` of dimension `d` and index `i`.

        Most of the implementation of this class is left as exercises.
        """

        #: The :class:`~.reference_elements.ReferenceCell`
        #: over which the element is defined.
        self.cell = cell
        #: The polynomial degree of the element. We assume the element
        #: spans the complete polynomial space.
        self.degree = degree
        #: The list of coordinate tuples corresponding to the nodes of
        #: the element.
        self.nodes = nodes
        #: A dictionary of dictionaries such that ``entity_nodes[d][i]``
        #: is the list of nodes associated with entity `(d, i)`.
        self.entity_nodes = entity_nodes

        if entity_nodes:
            #: ``nodes_per_entity[d]`` is the number of nodes
            #: associated with an entity of dimension d.
            self.nodes_per_entity = np.array(
                [len(entity_nodes[d][0]) for d in range(cell.dim + 1)]
            )

        # Construct the Vandermonde matrix for the nodes and invert it (Equation 2.9)
        V = vandermonde_matrix(self.cell, self.degree, self.nodes)
        self.basis_coefs = np.linalg.inv(V)

        #: The number of nodes in this element.
        self.node_count = nodes.shape[0]

    def tabulate(self, points, grad=False):
        """Evaluate the basis functions of this finite element at the points
        provided.

        :param points: a list of coordinate tuples at which to
            tabulate the basis.
        :param grad: whether to return the tabulation of the basis or the
            tabulation of the gradient of the basis.

        :result: an array containing the value of each basis function
            at each point. If `grad` is `True`, the gradient vector of
            each basis vector at each point is returned as a rank 3
            array. The shape of the array is (points, nodes) if
            ``grad`` is ``False`` and (points, nodes, dim) if ``grad``
            is ``True``.

        The implementation of this method is left as an :ref:`exercise
        <ex-tabulate>`.

        """
        # 1. Evaluate the Vandermonde matrix (or its gradient tensor)
        V = vandermonde_matrix(self.cell, self.degree, points, grad=grad)
        
        # 2. Multiply by the basis coefficients
        if grad:
            # Contract the 'terms' dimension (j) to get shape (points, nodes, dim)
            return np.einsum("ijk,jl->ilk", V, self.basis_coefs)
        else:
            # Standard 2D matrix multiplication
            return np.dot(V, self.basis_coefs)

    def interpolate(self, fn):
        """Interpolate fn onto this finite element by evaluating it
        at each of the nodes.

        :param fn: A function ``fn(X)`` which takes a coordinate
           vector and returns a scalar value.

        :returns: A vector containing the value of ``fn`` at each node
           of this element.

        The implementation of this method is left as an :ref:`exercise
        <ex-interpolate>`.

        """

        return np.array([fn(x) for x in self.nodes])

    def __repr__(self):
        return "%s(%s, %s)" % (self.__class__.__name__, self.cell, self.degree)


class LagrangeElement(FiniteElement):
    def __init__(self, cell, degree):
        """An equispaced Lagrange finite element.

        :param cell: the :class:`~.reference_elements.ReferenceCell`
            over which the element is defined.
        :param degree: the
            polynomial degree of the element. We assume the element
            spans the complete polynomial space.

        The implementation of this class is left as an :ref:`exercise
        <ex-lagrange-element>`.
        """
        # Use lagrange_points to obtain the set of equispaced nodes
        nodes = lagrange_points(cell, degree)

        entity_nodes = {d: {} for d in range(cell.dim + 1)}
        
        node_idx = 0
        
        for d in range(cell.dim + 1):
            for e in range(len(cell.topology[d])):
                if d == 0:
                    num_nodes = 1
                elif d == 1:
                    num_nodes = max(0, degree - 1)
                elif d == 2:
                    num_nodes = max(0, (degree - 1) * (degree - 2) // 2)
                    
                entity_nodes[d][e] = list(range(node_idx, node_idx + num_nodes))
                node_idx += num_nodes
        
        # Call the __init__ method on the FiniteElement class to set up the basis coefficients
        super(LagrangeElement, self).__init__(cell, degree, nodes, entity_nodes=entity_nodes)
