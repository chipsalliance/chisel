// SPDX-License-Identifier: Apache-2.0

package chiselTests.experimental.hierarchy

import chisel3.Module
import chisel3.experimental.hierarchy.{instantiable, public}

abstract class PublicConstructorValBase(val x: Int) extends Module

@instantiable
class PublicConstructorVal(@public override val x: Int) extends PublicConstructorValBase(x)
